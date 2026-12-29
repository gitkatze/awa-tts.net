// Ported from awa-tts (Copyright 2026 awa-tts contributors).
// SPDX-License-Identifier: Apache-2.0
namespace AwaTts;

internal static partial class Engine
{
    static void NormalizeRms(Span<float> frames, int count, int dimensions)
    {
        float inverseDimensions = 1.0f / dimensions;
        for (int t = 0; t < count; t++)
        {
            Span<float> frame = frames.Slice(t * dimensions, dimensions);
            float sum = 0;
            for (int d = 0; d < dimensions; d++) sum += frame[d] * frame[d];
            float scale = 1.0f / MathF.Sqrt(sum * inverseDimensions + 1.2e-7f);
            for (int d = 0; d < dimensions; d++) frame[d] *= scale;
        }
    }

    static void RunConvNeXtStack(Span<float> frames, Span<float> scratch, int count, int dimensions,
        int offset, int loops, int totalLoops, ReadOnlySpan<float> film, PackedStack stack)
    {
        int kernel = stack.KernelSize;
        Span<float> convolution = stackalloc float[dimensions];
        Span<float> gain = stackalloc float[dimensions];
        float inverseDimensions = 1.0f / dimensions;

        for (int layer = 0; layer < loops; layer++)
        {
            int dilation = 1 << (layer % 3);
            ReadOnlySpan<float> weight = film.Slice((offset + layer) * dimensions, dimensions);
            ReadOnlySpan<float> bias = film.Slice((totalLoops + offset + layer) * dimensions, dimensions);
            for (int d = 0; d < dimensions; d++) gain[d] = 1 + weight[d];

            for (int t = 0; t < count; t++)
            {
                ReadOnlySpan<float> frame = frames.Slice(t * dimensions, dimensions);
                float sum = 0;
                for (int d = 0; d < dimensions; d++) sum += frame[d] * frame[d];
                float scale = 1.0f / MathF.Sqrt(sum * inverseDimensions + 1.2e-7f);
                Span<float> normalized = scratch.Slice(t * dimensions, dimensions);
                for (int d = 0; d < dimensions; d++)
                    normalized[d] = frame[d] * (scale * gain[d]) + bias[d];
            }

            for (int t = 0; t < count; t++)
            {
                convolution.Clear();
                for (int tap = 0; tap < kernel; tap++)
                {
                    int index = t + (tap - kernel / 2) * dilation;
                    if ((uint)index >= (uint)count) continue;
                    ReadOnlySpan<float> frame = scratch.Slice(index * dimensions, dimensions);
                    ReadOnlySpan<float> coefficients = stack.Depthwise.AsSpan(tap * dimensions, dimensions);
                    for (int d = 0; d < dimensions; d++)
                        convolution[d] += frame[d] * coefficients[d];
                }
                Span<float> output = frames.Slice(t * dimensions, dimensions);
                for (int n = 0; n < stack.Input.Length; n += dimensions)
                {
                    float activation = 0;
                    for (int d = 0; d < dimensions; d++)
                        activation += convolution[d] * stack.Input[n + d];
                    if (!(activation > 0)) continue;
                    for (int d = 0; d < dimensions; d++)
                        output[d] += activation * stack.Output[n + d];
                }
            }
        }
        NormalizeRms(frames, count, dimensions);
    }

    internal static float[]? Synthesize(Model M, string text, VocoderTier tier)
    {
        var ids = new List<int>();
        var pit = new List<int>();
        float[] pcm = [];
        if (!TryGetPhonemes(text, ids, pit)) return null;
        int L = ids.Count, D = M.c.D, nl = M.c.el + M.c.dl;

        var pros = new float[L * N_PROS];
        ComputeProsody(ids, pit, L, pros);

        // Encoder input: rn([art[ids], pros] @ in_proj)
        float[] h; h = new float[L * D];
        for (int i = 0; i < L; i++)
        {
            ReadOnlySpan<float> pi = pros.AsSpan(i * N_PROS);
            for (int d = 0; d < D; d++)
            {
                float s = 0;
                for (int j = 0; j < N_ART; j++) s += ArticulatoryFeatures[ids[i], j] * M.in_proj[j * D + d];
                for (int j = 0; j < N_PROS; j++) s += pi[j] * M.in_proj[(N_ART + j) * D + d];
                h[i * D + d] = s;
            }
        }
        NormalizeRms(h, L, D);
        var scratch = new float[L * D];
        RunConvNeXtStack(h, scratch, L, D, 0, M.c.el, nl, M.Film, M.Encoder);

        // Durations
        var dur = new int[L];
        int T = 0;
        for (int i = 0; i < L; i++)
        {
            float d0 = M.BaseDurations[ids[i]] + M.durb[0], d1 = M.durb[1];
            for (int d = 0; d < D; d++) { d0 += h[i * D + d] * M.dur_w[d * 2]; d1 += h[i * D + d] * M.dur_w[d * 2 + 1]; }
            for (int j = 0; j < N_PROS; j++) { d0 += pros[i * N_PROS + j] * M.dur_lin[j * 2]; d1 += pros[i * N_PROS + j] * M.dur_lin[j * 2 + 1]; }
            bool on = (ids[i] == 1 || ids[i] == 2 || ids[i] == 4 || ids[i] >= 8 || d1 > 0.0f);
            float c0 = d0 < 0.0f ? 0.0f : (d0 > 6.0f ? 6.0f : d0);
            int di = on ? (int)Numeric.RoundToInteger(Numeric.ExpMinusOne(c0)) : 0;
            if (on && di < 1) di = 1;
            dur[i] = di; T += di;
        }
        if (T <= 0) return null;

        // Expand to frame level + x_pos
        int[] ix; ix = new int[T];
        float[] hd; float[] f0_macro; float[] x_r0; float[] x_r1;
        hd = new float[T * D]; f0_macro = new float[T]; x_r0 = new float[T]; x_r1 = new float[T];
        int cur = 0;
        Span<float> xp = stackalloc float[4];
        for (int i = 0; i < L; i++)
        {
            int di = dur[i];
            xp[2] = (float)Numeric.LogOnePlus((double)di) * 0.25f;
            for (int off = 0; off < di; off++, cur++)
            {
                ix[cur] = i;
                float rel = ((float)off + 0.5f) / (float)di;
                float edge = (float)(off < di - 1 - off ? off : di - 1 - off);
                if (edge > 8.0f) edge = 8.0f;
                xp[0] = rel; xp[1] = 1.0f - rel; xp[3] = edge * 0.125f;
                x_r0[cur] = rel; x_r1[cur] = 1.0f - rel;
                for (int d = 0; d < D; d++)
                {
                    float s = h[i * D + d];
                    for (int k = 0; k < 4; k++) s += xp[k] * M.pos[k * D + d];
                    hd[cur * D + d] = s;
                }
            }
        }
        NormalizeRms(hd, T, D);
        if (scratch.Length < hd.Length) scratch = new float[hd.Length];
        RunConvNeXtStack(hd, scratch, T, D, M.c.el, M.c.dl, nl, M.Film, M.Decoder);

        // Dual-scale F0: Bezier macro + asymmetric exp smoothing + frame micro-prosody (hd @ f0_d)
        float[] f0_q; f0_q = new float[L * 3];
        for (int i = 0; i < L; i++)
        {
            for (int k = 0; k < 3; k++)
            {
                float s = 0;
                for (int j = 0; j < N_PROS; j++) s += pros[i * N_PROS + j] * M.f0_lin[j * 3 + k];
                for (int d = 0; d < D; d++) s += h[i * D + d] * M.f0_h[d * 3 + k];
                f0_q[i * 3 + k] = s;
            }
            if (M.has_coart_prior)
            {
                ReadOnlySpan<float> p = pros.AsSpan(i * N_PROS);
                float decl = -0.14f * p[4] - 0.12f * p[8] - 0.08f * p[9];
                float qr = 0.28f * p[10];
                float ap0 = M.alpha_pros[0];
                f0_q[i * 3 + 0] += ap0 * (decl - 0.08f * p[1] + 0.10f * p[2] + 0.16f * p[3]);
                f0_q[i * 3 + 1] += ap0 * (decl - 0.08f * p[1] + 0.12f * p[2] + 0.14f * p[3] + 0.4f * qr);
                f0_q[i * 3 + 2] += ap0 * (decl - 0.09f * p[1] + 0.10f * p[2] - 0.04f * p[3] + qr);
            }
        }
        for (int t = 0; t < T; t++)
        {
            ReadOnlySpan<float> fq = f0_q.AsSpan(ix[t] * 3);
            float r0 = x_r0[t], r1 = x_r1[t];
            f0_macro[t] = r1 * r1 * fq[0] + 2.0f * r0 * r1 * fq[1] + r0 * r0 * fq[2];
        }
        static float softplus_clamp(float x)
        {
            float v = (x > 20.0f) ? x : (float)Numeric.LogOnePlus(Math.Exp(x));
            return v < 0.15f ? 0.15f : (v > 5.0f ? 5.0f : v);
        }
        float tf = softplus_clamp(M.f0_tau[0]), tb = softplus_clamp(M.f0_tau[1]);
        Span<float> kern = stackalloc float[11]; float ksum = 0;
        for (int k = 0; k < 5; k++) { kern[k] = (float)Math.Exp(-(double)(5 - k) / tf); ksum += kern[k]; }
        kern[5] = 1.0f; ksum += 1.0f;
        for (int k = 0; k < 5; k++) { kern[6 + k] = (float)Math.Exp(-(double)(k + 1) / tb); ksum += kern[6 + k]; }
        for (int k = 0; k < 11; k++) kern[k] /= ksum;

        float[] f0; f0 = new float[T];
        for (int t = 0; t < T; t++)
        {
            float sm = 0;
            for (int k = 0; k < 11; k++)
            {
                int s = t + k - 5;
                if (s >= 0 && s < T) sm += f0_macro[s] * kern[k];
            }
            float fd = 0;
            for (int d = 0; d < D; d++) fd += hd[t * D + d] * M.f0_d[d];
            f0[t] = sm + fd + M.f0_bias;
        }

        ProjectAcousticFrames(M, hd, ids, ix, tier == VocoderTier.HighQuality, out float[] harmonic, out float[] noise);
        switch (tier)
        {
            case VocoderTier.HighQuality:
                RenderHighQuality(f0, harmonic, noise, T, M.glottal_phase, M.c.n_phase, dur[0], dur[^1], ref pcm);
                break;
            case VocoderTier.Microcontroller:
                RenderMicrocontroller(f0, harmonic, noise, T, M.c.ch, M.c.cn, M.glottal_phase, M.c.n_phase, dur[0], dur[^1], ref pcm);
                break;
            default:
                RenderApu(f0, harmonic, noise, T, M.c.ch, M.c.cn, M.glottal_phase, M.c.n_phase, dur[0], dur[^1], ref pcm);
                break;
        }
        return pcm;
    }

    private static void ProjectAcousticFrames(Model model, ReadOnlySpan<float> frames, List<int> ids,
        ReadOnlySpan<int> frameToPhoneme, bool highQuality, out float[] harmonic, out float[] noise)
    {
        int framesCount = frameToPhoneme.Length;
        int dimensions = model.c.D;
        int ch = model.c.ch, cn = model.c.cn;
        int harmonicSize = highQuality ? N_BINS_H : ch;
        int noiseSize = highQuality ? N_BINS_N : cn;
        harmonic = new float[framesCount * harmonicSize];
        noise = new float[framesCount * noiseSize];

        Span<int> neighbors = stackalloc int[5];
        Span<float> harmonicCoefficients = stackalloc float[ch];
        Span<float> noiseCoefficients = stackalloc float[cn];
        Span<float> harmonicMel = stackalloc float[64];
        Span<float> noiseMel = stackalloc float[32];

        for (int t = 0; t < framesCount; t++)
        {
            int phoneme = ids[frameToPhoneme[t]];
            if (model.has_coart_prior)
            {
                for (int i = 0; i < neighbors.Length; i++)
                    neighbors[i] = ids[frameToPhoneme[Math.Clamp(t + i - 2, 0, framesCount - 1)]];
            }
            ReadOnlySpan<float> kernel = CoarticulationKernel(phoneme, model.has_spring_prior);
            ReadOnlySpan<float> frame = frames.Slice(t * dimensions, dimensions);
            ProjectCoefficients(frame, model.HarmonicBand.Weights, model.mcep_mean.AsSpan(0, ch), harmonicCoefficients);
            ProjectCoefficients(frame, model.NoiseBand.Weights, model.mcep_mean.AsSpan(ch, cn), noiseCoefficients);

            Span<float> harmonicOut = harmonic.AsSpan(t * harmonicSize, harmonicSize);
            Span<float> noiseOut = noise.AsSpan(t * noiseSize, noiseSize);
            if (highQuality && model.has_coart_prior)
            {
                RenderCoarticulatedBand(harmonicCoefficients, model.HarmonicBand, model.prior_sh64,
                    neighbors, kernel, model.alpha_prior[0], harmonicMel, harmonicOut);
                RenderCoarticulatedBand(noiseCoefficients, model.NoiseBand, model.prior_sn32,
                    neighbors, kernel, model.alpha_prior[1], noiseMel, noiseOut);
                continue;
            }

            if (model.has_coart_prior)
            {
                AddCompactPrior(harmonicCoefficients, model.prior_h, neighbors, kernel, model.alpha_prior[0]);
                AddCompactPrior(noiseCoefficients, model.prior_n, neighbors, kernel, model.alpha_prior[1]);
            }
            else if (model.has_prior)
            {
                AddPrior(harmonicCoefficients, model.prior_h.AsSpan(phoneme * ch), model.alpha_prior[0]);
                AddPrior(noiseCoefficients, model.prior_n.AsSpan(phoneme * cn), model.alpha_prior[1]);
            }

            if (highQuality)
            {
                ExpandSpectrum(harmonicCoefficients, model.HarmonicBand.Basis, harmonicOut);
                ExpandSpectrum(noiseCoefficients, model.NoiseBand.Basis, noiseOut);
            }
            else
            {
                harmonicCoefficients.CopyTo(harmonicOut);
                noiseCoefficients.CopyTo(noiseOut);
            }
        }
    }

    private static void ProjectCoefficients(ReadOnlySpan<float> frame, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> mean, Span<float> coefficients)
    {
        for (int k = 0; k < coefficients.Length; k++)
        {
            float sum = 0;
            ReadOnlySpan<float> row = weights.Slice(k * frame.Length, frame.Length);
            for (int d = 0; d < frame.Length; d++)
                sum += frame[d] * row[d];
            coefficients[k] = sum + mean[k];
        }
    }

    private static ReadOnlySpan<float> CoarticulationKernel(int id, bool spring)
    {
        if (!spring) return [0.10f, 0.22f, 0.36f, 0.22f, 0.10f];
        if (id is (>= ID_A and <= ID_O) or ID_N0 or (>= ID_M and <= ID_W) or ID_N or (>= ID_MY and <= ID_RY))
            return [0.12f, 0.23f, 0.30f, 0.23f, 0.12f];
        if (id is ID_K or ID_G or ID_T or ID_D or ID_B or ID_P or ID_J or ID_CL
            or (>= ID_CH and <= ID_GY) or ID_BY or ID_PY or (>= ID_TY and <= ID_GW))
            return [0.02f, 0.10f, 0.76f, 0.10f, 0.02f];
        return [0.06f, 0.18f, 0.52f, 0.18f, 0.06f];
    }

    private static void AddPrior(Span<float> coefficients, ReadOnlySpan<float> prior, float alpha)
    {
        for (int k = 0; k < coefficients.Length; k++)
            coefficients[k] += alpha * prior[k];
    }

    private static void AddCompactPrior(Span<float> coefficients, ReadOnlySpan<float> prior,
        ReadOnlySpan<int> neighbors, ReadOnlySpan<float> kernel, float alpha)
    {
        for (int k = 0; k < coefficients.Length; k++)
        {
            float sum = 0;
            for (int i = 0; i < neighbors.Length; i++)
                sum += kernel[i] * prior[neighbors[i] * coefficients.Length + k];
            coefficients[k] += sum * alpha;
        }
    }

    private static void ExpandSpectrum(ReadOnlySpan<float> coefficients, ReadOnlySpan<float> basis, Span<float> spectrum)
    {
        spectrum.Fill(coefficients[0]);
        for (int k = 1; k < coefficients.Length; k++)
        {
            ReadOnlySpan<float> row = basis.Slice(k * spectrum.Length, spectrum.Length);
            for (int b = 0; b < spectrum.Length; b++)
                spectrum[b] += coefficients[k] * row[b];
        }
    }

    private static void RenderCoarticulatedBand(ReadOnlySpan<float> coefficients, SpectralBand band,
        ReadOnlySpan<float> prior, ReadOnlySpan<int> neighbors, ReadOnlySpan<float> kernel, float alpha,
        Span<float> mel, Span<float> spectrum)
    {
        mel.Clear();
        for (int i = 0; i < neighbors.Length; i++)
            AddPrior(mel, prior.Slice(neighbors[i] * mel.Length), alpha * kernel[i]);
        for (int k = 0; k < coefficients.Length; k++)
            AddPrior(mel, band.Basis.AsSpan(k * mel.Length), coefficients[k]);

        for (int b = 0; b < spectrum.Length; b++)
        {
            (int index, float fraction) = band.Interpolation[b];
            spectrum[b] = mel[index] + (mel[index + 1] - mel[index]) * fraction;
        }
    }
}
