// Ported from awa-tts (Copyright 2026 awa-tts contributors).
// SPDX-License-Identifier: Apache-2.0
namespace AwaTts;

internal static partial class Engine
{
    private const float TwoPi = 6.28318530717958647692f;

    static float FastLog(float x)
    {
        if (x <= 1e-30f) return -69.07755f;
        uint bits = BitConverter.SingleToUInt32Bits(x);
        int exponent = (int)((bits >> 23) & 0xFF) - 127;
        float mantissa = BitConverter.UInt32BitsToSingle((bits & 0x007FFFFF) | 0x3F800000);
        if (mantissa > 1.41421356f)
        {
            mantissa *= 0.5f;
            exponent++;
        }
        float t = (mantissa - 1) / (mantissa + 1);
        float t2 = t * t;
        float series = t * (2 + t2 * (0.66666667f + t2 * (0.4f + t2 * 0.28571429f)));
        return exponent * 0.69314718f + series;
    }

    static float FastExp(float x)
    {
        x = Math.Clamp(x, -80.0f, 80.0f);
        float kd = Numeric.Floor(x * 1.44269504f + 0.5f);
        int k = (int)kd;
        float r = x - kd * 0.69314718f;
        float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * 0.00833333f))));
        uint bits = (uint)(k + 127) << 23;
        float sc = BitConverter.UInt32BitsToSingle(bits);
        return p * sc;
    }

    static void FastSinCos(float x, out float s_out, out float c_out)
    {
        float kd = Numeric.Floor(x * 0.63661977f + 0.5f);
        int q = (int)kd & 3;
        float r = (x - kd * 1.57079637f) + kd * 4.371139e-8f;
        float r2 = r * r;
        float sv = r * (1.0f + r2 * (-0.16666667f + r2 * (0.00833333f - r2 * 0.0001984127f)));
        float cv = 1.0f + r2 * (-0.5f + r2 * (0.04166667f - r2 * 0.0013888889f));
        float a = (q & 1) != 0 ? cv : sv;
        float b = (q & 1) != 0 ? sv : cv;
        s_out = (q & 2) != 0 ? -a : a;
        c_out = ((q + 1) & 2) != 0 ? -b : b;
    }

    // ---------------- Tier 3 (HQ): Fast Precomputed Real-FFT (N/2-pt Complex) & 24kHz Vocoder ----------------
    private sealed class RealFFTPlan
    {
        private int N, M;
        private float inverseHalfSize;
        readonly ushort[] bitrev = new ushort[256];
        readonly float[] tw_r = new float[256]; float[] tw_i = new float[256];
        readonly float[] rtw_r = new float[256]; float[] rtw_i = new float[256];

        public void init(int n)
        {
            N = n; M = n / 2;
            inverseHalfSize = 1.0f / M;
            int bits = 0; for (int t = M; t > 1; t >>= 1) bits++;
            for (int i = 0; i < M; i++)
            {
                int r = 0, x = i;
                for (int b = 0; b < bits; b++) { r = (r << 1) | (x & 1); x >>= 1; }
                bitrev[i] = (ushort)r;
            }
            for (int k = 0; k < M; k++)
            {
                FastSinCos(-TwoPi * k * inverseHalfSize, out tw_i[k], out tw_r[k]);
                FastSinCos(-TwoPi * k * (0.5f * inverseHalfSize), out rtw_i[k], out rtw_r[k]);
            }
        }

        private void ComplexFftForward(Span<float> re, Span<float> im)
        {
            for (int i = 0; i < M; i++)
            {
                int j = bitrev[i];
                if (i < j)
                {
                    float tr = re[i]; re[i] = re[j]; re[j] = tr;
                    float ti = im[i]; im[i] = im[j]; im[j] = ti;
                }
            }
            // The first two radix-2 stages only need the twiddles 1 and -i.
            for (int i = 0; i < M; i += 4)
            {
                float sumReal01 = re[i] + re[i + 1], sumImag01 = im[i] + im[i + 1];
                float diffReal01 = re[i] - re[i + 1], diffImag01 = im[i] - im[i + 1];
                float sumReal23 = re[i + 2] + re[i + 3], sumImag23 = im[i + 2] + im[i + 3];
                float diffReal23 = re[i + 2] - re[i + 3], diffImag23 = im[i + 2] - im[i + 3];
                re[i] = sumReal01 + sumReal23; im[i] = sumImag01 + sumImag23;
                re[i + 2] = sumReal01 - sumReal23; im[i + 2] = sumImag01 - sumImag23;
                re[i + 1] = diffReal01 + diffImag23; im[i + 1] = diffImag01 - diffReal23;
                re[i + 3] = diffReal01 - diffImag23; im[i + 3] = diffImag01 + diffReal23;
            }
            for (int len = 8; len <= M; len <<= 1)
            {
                int half = len >> 1;
                int step = M / len;
                for (int i = 0; i < M; i += len)
                {
                    int tw = 0;
                    for (int j = 0; j < half; j++, tw += step)
                    {
                        float wr = tw_r[tw], wi = tw_i[tw];
                        int u = i + j, v = u + half;
                        float tr = re[v] * wr - im[v] * wi;
                        float ti = re[v] * wi + im[v] * wr;
                        re[v] = re[u] - tr; im[v] = im[u] - ti;
                        re[u] += tr; im[u] += ti;
                    }
                }
            }
        }

        public void Forward(ReadOnlySpan<float> input, Span<float> out_r, Span<float> out_i)
        {
            Span<float> zr = stackalloc float[256]; Span<float> zi = stackalloc float[256];
            for (int k = 0; k < M; k++) { zr[k] = input[2 * k]; zi[k] = input[2 * k + 1]; }
            ComplexFftForward(zr, zi);
            out_r[0] = zr[0] + zi[0]; out_i[0] = 0.0f;
            out_r[M] = zr[0] - zi[0]; out_i[M] = 0.0f;
            for (int k = 1; k < M; k++)
            {
                int mk = M - k;
                float er = 0.5f * (zr[k] + zr[mk]), ei = 0.5f * (zi[k] - zi[mk]);
                float or_ = 0.5f * (zi[k] + zi[mk]), oi = 0.5f * (zr[mk] - zr[k]);
                float wr = rtw_r[k], wi = rtw_i[k];
                float tr = or_ * wr - oi * wi, ti = or_ * wi + oi * wr;
                out_r[k] = er + tr; out_i[k] = ei + ti;
            }
        }

        public void Inverse(ReadOnlySpan<float> in_r, ReadOnlySpan<float> in_i, Span<float> output)
        {
            Span<float> zr = stackalloc float[256]; Span<float> zi = stackalloc float[256];
            zr[0] = 0.5f * (in_r[0] + in_r[M]);
            zi[0] = -0.5f * (in_r[0] - in_r[M]);
            for (int k = 1; k < M; k++)
            {
                int mk = M - k;
                float er = 0.5f * (in_r[k] + in_r[mk]), ei = 0.5f * (in_i[k] - in_i[mk]);
                float dr = 0.5f * (in_r[k] - in_r[mk]), di = 0.5f * (in_i[k] + in_i[mk]);
                float wr = rtw_r[k], wi = -rtw_i[k];
                float or_ = dr * wr - di * wi, oi = dr * wi + di * wr;
                zr[k] = er - oi; zi[k] = -(ei + or_);
            }
            ComplexFftForward(zr, zi);
            for (int k = 0; k < M; k++)
            {
                output[2 * k] = zr[k] * inverseHalfSize;
                output[2 * k + 1] = -zi[k] * inverseHalfSize;
            }
        }

        // Compute minimum-phase Hilbert phase ci[0..M] from clamped logmag[0..M] (linear operator!)
        public void GetMinimumPhase(ReadOnlySpan<float> logmag, Span<float> lm_clamped, Span<float> ci_out)
        {
            Span<float> zr = stackalloc float[M];
            Span<float> zi = stackalloc float[M];
            Span<float> cepstrum = stackalloc float[N];
            for (int k = 0; k <= M; k++)
                lm_clamped[k] = Math.Clamp(logmag[k], -14, 6);

            // The input is purely real. Only the causal half of the inverse is needed.
            zr[0] = 0.5f * (lm_clamped[0] + lm_clamped[M]);
            zi[0] = -0.5f * (lm_clamped[0] - lm_clamped[M]);
            for (int k = 1; k < M; k++)
            {
                float even = 0.5f * (lm_clamped[k] + lm_clamped[M - k]);
                float odd = 0.5f * (lm_clamped[k] - lm_clamped[M - k]);
                zr[k] = even + odd * rtw_i[k];
                zi[k] = -(odd * rtw_r[k]);
            }
            ComplexFftForward(zr, zi);
            float doubledScale = 2 * inverseHalfSize;
            cepstrum[0] = zr[0] * inverseHalfSize;
            cepstrum[1] = -zi[0] * doubledScale;
            for (int k = 1; k < M / 2; k++)
            {
                cepstrum[2 * k] = zr[k] * doubledScale;
                cepstrum[2 * k + 1] = -zi[k] * doubledScale;
            }
            cepstrum[M] = zr[M / 2] * inverseHalfSize;
            cepstrum[(M + 1)..].Clear();

            for (int k = 0; k < M; k++)
            {
                zr[k] = cepstrum[2 * k];
                zi[k] = cepstrum[2 * k + 1];
            }
            ComplexFftForward(zr, zi);
            ci_out[0] = ci_out[M] = 0;
            for (int k = 1; k < M; k++)
            {
                int mirror = M - k;
                float evenImaginary = 0.5f * (zi[k] - zi[mirror]);
                float oddReal = 0.5f * (zi[k] + zi[mirror]);
                float oddImaginary = 0.5f * (zr[mirror] - zr[k]);
                ci_out[k] = evenImaginary + (oddReal * rtw_i[k] + oddImaginary * rtw_r[k]);
            }
        }

        public void GetMinimumPhaseResponse(ReadOnlySpan<float> logmag, Span<float> hr, Span<float> hi)
        {
            Span<float> lm = stackalloc float[257]; Span<float> ci = stackalloc float[257];
            GetMinimumPhase(logmag, lm, ci);
            for (int k = 0; k <= M; k++)
            {
                float g = FastExp(lm[k]);
                float s, c; FastSinCos(ci[k], out s, out c);
                hr[k] = g * c;
                hi[k] = (k == 0 || k == M) ? 0.0f : (g * s);
            }
        }
    }

    static void RenderHighQuality(ReadOnlySpan<float> logf0, ReadOnlySpan<float> spec_h, ReadOnlySpan<float> spec_n, int T,
        ReadOnlySpan<float> phase, int n_phase, int end0, int end1, ref float[] pcm)
    {
        int count = T * HOP;
        const int harmonicHalf = N_FFT_H / 2;
        const int noiseHalf = N_FFT_N / 2;
        const int harmonicHop = N_FFT_H / 4;
        const int noiseHop = N_FFT_N / 4;
        int harmonicWindows = count / harmonicHop + 3;
        int noiseWindows = count / noiseHop + 3;
        var input = new float[harmonicWindows * harmonicHop + N_FFT_H + harmonicHalf];
        var output = new float[count + 2 * N_FFT_H];
        var pitch = new float[T];
        for (int t = 0; t < T; t++)
            pitch[t] = PitchHz(logf0[t]);

        // Store the band-limited pulse directly in the input for the overlap-add windows.
        Span<float> pulse = input.AsSpan(harmonicHalf, count);
        float cycle = 0;
        for (int t = 0; t < T; t++)
        {
            float frequency = pitch[t];
            float ratio = FastExp(FastLog(pitch[Math.Min(t + 1, T - 1)] / frequency) * (1.0f / HOP));
            for (int j = 0; j < HOP; j++)
            {
                cycle += frequency * (1.0f / SR);
                if (cycle >= 1) cycle -= 1;
                float angle = TwoPi * cycle;
                float harmonics = MathF.Max(1, (0.47f * SR) / frequency);
                float wholeHarmonics = MathF.Floor(harmonics);
                FastSinCos(angle * 0.5f, out float sinHalf, out float cosHalf);
                FastSinCos((wholeHarmonics + 0.5f) * angle, out float sinLast, out float cosLast);
                float cosNext = cosLast * cosHalf - sinLast * sinHalf;
                float denominator = 2 * sinHalf;
                float sum = MathF.Abs(denominator) < 1e-6f ? wholeHarmonics : sinLast / denominator - 0.5f;
                pulse[t * HOP + j] = (sum + (harmonics - wholeHarmonics) * cosNext) * MathF.Sqrt(2 / harmonics);
                frequency *= ratio;
            }
        }

        Span<float> extraPhase = stackalloc float[N_BINS_H];
        extraPhase.Clear();
        for (int i = 0; i < n_phase; i++)
        {
            float value = 2 * phase[i] / (1 + (i + 1) * 0.25f);
            float step = TwoPi * (i + 1) * (1.0f / N_FFT_H);
            for (int k = 1; k < N_BINS_H - 1; k++)
            {
                FastSinCos(step * k, out float sin, out _);
                extraPhase[k] += value * sin;
            }
        }

        Span<float> logCurrent = stackalloc float[N_BINS_H];
        Span<float> phaseCurrent = stackalloc float[N_BINS_H];
        Span<float> logNext = stackalloc float[N_BINS_H];
        Span<float> phaseNext = stackalloc float[N_BINS_H];
        Span<float> realFilter = stackalloc float[N_BINS_H];
        Span<float> imaginaryFilter = stackalloc float[N_BINS_H];
        int currentFrame = -1;
        int nextFrame = -1;
        for (int j = 0; j < harmonicWindows; j++)
        {
            int window = Math.Min(j, 2 * T - 1);
            int p = window / 2;
            int q = Math.Min((window + 1) / 2, T - 1);
            if (p != currentFrame)
            {
                if (p == nextFrame)
                {
                    logNext.CopyTo(logCurrent);
                    phaseNext.CopyTo(phaseCurrent);
                }
                else
                {
                    HarmonicPlan.GetMinimumPhase(spec_h[(p * N_BINS_H)..], logCurrent, phaseCurrent);
                }
                currentFrame = p;
            }
            if (q != p && q != nextFrame)
            {
                HarmonicPlan.GetMinimumPhase(spec_h[(q * N_BINS_H)..], logNext, phaseNext);
                nextFrame = q;
            }
            for (int k = 0; k < N_BINS_H; k++)
            {
                float magnitude = q == p ? logCurrent[k] : 0.5f * (logCurrent[k] + logNext[k]);
                float angle = q == p ? phaseCurrent[k] : 0.5f * (phaseCurrent[k] + phaseNext[k]);
                float gain = FastExp(magnitude);
                FastSinCos(angle + extraPhase[k], out float sin, out float cos);
                realFilter[k] = gain * cos;
                imaginaryFilter[k] = gain * sin;
            }

            int offset = j * harmonicHop;
            FilterWindow(HarmonicPlan, HarmonicWindow, HarmonicOutputWindow, input.AsSpan(offset),
                realFilter, imaginaryFilter, output.AsSpan(offset));
        }

        // Sum four signed SplitMix64 lanes to generate the upstream noise sequence.
        input.AsSpan(0, noiseHalf).Clear();
        input.AsSpan(noiseHalf + count).Clear();
        Span<float> noise = input.AsSpan(noiseHalf, count);
        ulong state = 0;
        for (int i = 0; i < noise.Length; i++)
        {
            state += 0x9E3779B97F4A7C15UL;
            ulong bits = (state ^ (state >> 30)) * 0xBF58476D1CE4E5B9UL;
            bits = (bits ^ (bits >> 27)) * 0x94D049BB133111EBUL;
            bits ^= bits >> 31;
            int total = (short)bits + (short)(bits >> 16) + (short)(bits >> 32) + (short)(bits >> 48);
            noise[i] = total * 2.642902e-5f;
        }

        int previousNoiseFrame = -1;
        for (int j = 0; j < noiseWindows; j++)
        {
            int frame = Math.Min(j / 4, T - 1);
            if (frame != previousNoiseFrame)
            {
                NoisePlan.GetMinimumPhaseResponse(spec_n[(frame * N_BINS_N)..], realFilter, imaginaryFilter);
                previousNoiseFrame = frame;
            }
            int offset = j * noiseHop;
            FilterWindow(NoisePlan, NoiseWindow, NoiseOutputWindow, input.AsSpan(offset),
                realFilter, imaginaryFilter, output.AsSpan(offset + harmonicHalf - noiseHalf));
        }

        Span<float> samples = output.AsSpan(harmonicHalf, count);
        ApplyFadesAndLevel(samples, end0, end1);
        pcm = samples.ToArray();
    }

    private static void FilterWindow(RealFFTPlan plan, ReadOnlySpan<float> window, ReadOnlySpan<float> scaledWindow,
        ReadOnlySpan<float> input, ReadOnlySpan<float> realFilter, ReadOnlySpan<float> imaginaryFilter, Span<float> output)
    {
        int size = window.Length;
        int half = size / 2;
        Span<float> samples = stackalloc float[size];
        Span<float> real = stackalloc float[half + 1];
        Span<float> imaginary = stackalloc float[half + 1];
        for (int i = 0; i < size; i++) samples[i] = input[i] * window[i];
        plan.Forward(samples, real, imaginary);
        for (int k = 0; k <= half; k++)
        {
            float re = real[k], im = imaginary[k];
            real[k] = re * realFilter[k] - im * imaginaryFilter[k];
            imaginary[k] = re * imaginaryFilter[k] + im * realFilter[k];
        }
        imaginary[0] = imaginary[half] = 0;
        plan.Inverse(real, imaginary, samples);
        for (int i = 0; i < size; i++) output[i] += samples[i] * scaledWindow[i];
    }

    private static float PitchHz(float logPitch) => Math.Clamp(200.0f * FastExp(logPitch), 50, 1100);

    private static void ApplyFadesAndLevel(Span<float> samples, int startFrames, int endFrames)
    {
        float fadeIn = MathF.Max(1, startFrames * HOP * 0.25f);
        float fadeOut = MathF.Max(1, endFrames * HOP * 0.25f);
        float inverseFadeIn = 1 / fadeIn;
        float inverseFadeOut = 1 / fadeOut;
        int fadeInEnd = Math.Min(samples.Length, (int)(2 * fadeIn) + 1);
        for (int i = 0; i < fadeInEnd; i++)
            samples[i] *= FadeGain((i - fadeIn) * inverseFadeIn);
        int fadeOutStart = Math.Max(0, samples.Length - (int)(2 * fadeOut) - 1);
        for (int i = fadeOutStart; i < samples.Length; i++)
            samples[i] *= FadeGain((samples.Length - fadeOut - i) * inverseFadeOut);

        const int blockLength = 480;
        var levels = new float[samples.Length / blockLength];
        float peakLevel = -1e9f;
        for (int b = 0; b < levels.Length; b++)
        {
            ReadOnlySpan<float> block = samples.Slice(b * blockLength, blockLength);
            float power = 0;
            foreach (float sample in block) power += sample * sample;
            float level = 4.3429448f * FastLog(power * (1.0f / blockLength) + 1e-10f);
            levels[b] = level;
            peakLevel = MathF.Max(peakLevel, level);
        }

        float levelSum = 0;
        int loudBlocks = 0;
        foreach (float level in levels)
        {
            if (level <= peakLevel - 25) continue;
            levelSum += level;
            loudBlocks++;
        }
        float mean = loudBlocks != 0 ? levelSum / loudBlocks : -100;
        float volume = Math.Clamp(FastExp((-18 - mean) * 0.1151292546f), 0.5f, 2.5f);
        float peak = 0;
        for (int i = 0; i < samples.Length; i++)
        {
            samples[i] *= volume;
            peak = MathF.Max(peak, MathF.Abs(samples[i]));
        }
        if (peak > 0.97f)
        {
            float limit = 0.97f / peak;
            for (int i = 0; i < samples.Length; i++) samples[i] = Math.Clamp(samples[i] * limit, -0.99f, 0.99f);
        }
    }

    private static float FadeGain(float position)
    {
        if (position <= 0) return 0;
        if (position >= 1) return 1;
        FastSinCos((float)PI * position, out _, out float cos);
        return 0.5f - 0.5f * cos;
    }

    static float EvaluateMelDct(ReadOnlySpan<float> z, int n_coeff, float hz, float inv_mel_max)
    {
        float th = (FastLog(1.0f + hz * (1.0f / 700.0f)) * inv_mel_max) * (float)PI;
        // Chebyshev cosine recurrence: Numeric.Cos(k*th) = 2*c1*Numeric.Cos((k-1)*th) - Numeric.Cos((k-2)*th) (ZERO Numeric.Cos() inside loop!)
        float s1, c1; FastSinCos(th, out s1, out c1);
        float c_prev = 1.0f, c_cur = c1;
        float acc = z[0];
        if (n_coeff > 1) acc += z[1] * c_cur;
        for (int k = 2; k < n_coeff; k++)
        {
            float c_nxt = 2.0f * c1 * c_cur - c_prev;
            acc += z[k] * c_nxt;
            c_prev = c_cur; c_cur = c_nxt;
        }
        return acc < -14.0f ? -14.0f : (acc > 6.0f ? 6.0f : acc);
    }

    private static float SquaredDistance(ReadOnlySpan<float> current, ReadOnlySpan<float> reference)
    {
        float distance = 0;
        for (int i = 0; i < current.Length; i++)
        {
            float difference = current[i] - reference[i];
            distance += difference * difference;
        }
        return distance;
    }

    // ---------------- Tier 2 (MCU / Zero-FFT): 64-sample Wavetable + Dual-Biquad LFSR Noise ----------------
    static void RenderMicrocontroller(ReadOnlySpan<float> logf0, ReadOnlySpan<float> zh_all, ReadOnlySpan<float> zn_all,
                                int T, int ch, int cn, ReadOnlySpan<float> phase, int n_phase,
                                int end0, int end1, ref float[] pcm)
    {
        const int WT_N = 64;
        const int MaxPatchFrames = 3;
        const float PatchDistance = 3.0f;
        float inv_mel_max = 1.0f / FastLog(1.0f + 12000.0f / 700.0f);
        int n_samp = T * HOP;
        float[] output; output = new float[n_samp];

        // Precompute 12 coarse Mel noise anchor frequencies (600 Hz .. 10800 Hz)
        const int NB = 12;
        float[] n_hz = new float[NB];
        for (int b = 0; b < NB; b++)
        {
            float m = ((float)(b + 1) / (float)(NB + 1)) * FastLog(1.0f + 12000.0f / 700.0f);
            n_hz[b] = 700.0f * (FastExp(m) - 1.0f);
        }

        float[] wt_prev = new float[WT_N]; float[] wt_cur = new float[WT_N];
        wt_prev.AsSpan().Clear();
        float ph = 0.0f;
        uint lfsr = 0xACE1u;
        // Unconditionally stable Dual RBJ Biquad Bandpass states (Band 1: 0.7-3.8kHz breath, Band 2: 3.8-10.5kHz sibilants)
        float x1_1 = 0, x2_1 = 0, y1_1 = 0, y2_1 = 0;
        float x1_2 = 0, x2_2 = 0, y1_2 = 0, y2_2 = 0;

        bool IsSteady(ReadOnlySpan<float> harmonic, ReadOnlySpan<float> noise, int frame, int referenceFrame)
        {
            return SquaredDistance(harmonic.Slice(frame * ch, ch), harmonic.Slice(referenceFrame * ch, ch))
                + SquaredDistance(noise.Slice(frame * cn, cn), noise.Slice(referenceFrame * cn, cn)) < PatchDistance;
        }

        for (int patchStart = 0; patchStart < T;)
        {
            // Evaluate the final frame and cross-fade from the previous evaluation across the patch.
            int patchEnd = patchStart;
            int referenceFrame = patchStart - 1;
            while (patchStart > 0 && patchEnd + 1 < T && patchEnd + 1 - patchStart < MaxPatchFrames
                && IsSteady(zh_all, zn_all, patchEnd, referenceFrame)
                && IsSteady(zh_all, zn_all, patchEnd + 1, referenceFrame))
            {
                patchEnd++;
            }
            float f_cur = PitchHz(logf0[patchEnd]);

            // 1. Build 64-sample single-cycle wavetable directly from harmonic Mel-DCT zh (ZERO FFT!)
            ReadOnlySpan<float> zh = zh_all.Slice(patchEnd * ch, ch);
            float h_nyq = 0.46f * (float)SR / f_cur; if (h_nyq < 1.0f) h_nyq = 1.0f;
            int n_harm = (int)h_nyq; if (n_harm > 28) n_harm = 28;
            float norm_h = Numeric.Sqrt(2.0f / h_nyq);
            wt_cur.AsSpan().Clear();
            for (int m = 1; m <= n_harm; m++)
            {
                float fh = f_cur * (float)m;
                float lm = EvaluateMelDct(zh, ch, fh, inv_mel_max);
                float amp = FastExp(lm) * norm_h;
                if (amp < 1e-5f) continue;
                float gp = 0.0f;
                float bin_f = fh * (1.0f / SR);
                for (int i = 0; i < n_phase && i < 8; i++)
                {
                    float val = phase[i] / (1.0f + (float)(i + 1) * 0.25f);
                    float sv, cv; FastSinCos(TwoPi * (float)(i + 1) * bin_f, out sv, out cv);
                    gp += 2.0f * val * sv;
                }
                float p_harm = gp + 0.14f * (float)(m * (m - 1));
                float w_step = TwoPi * m * (1.0f / WT_N);
                float sw, cw, s0, c0;
                FastSinCos(w_step, out sw, out cw);
                FastSinCos(p_harm, out s0, out c0);
                float cr = c0, sr = s0;
                for (int i = 0; i < WT_N; i++)
                {
                    wt_cur[i] += amp * cr;
                    float ncr = cr * cw - sr * sw;
                    sr = cr * sw + sr * cw;
                    cr = ncr;
                }
            }
            if (patchStart == 0) wt_cur.AsSpan().CopyTo(wt_prev);

            // 2. Extract 2-band noise energy & centroids -> Unconditionally stable RBJ Biquad Bandpass!
            ReadOnlySpan<float> zn = zn_all.Slice(patchEnd * cn, cn);
            float p1_sum = 1e-12f, f1_sum = 0.0f, p2_sum = 1e-12f, f2_sum = 0.0f;
            for (int b = 0; b < NB; b++)
            {
                float lm = EvaluateMelDct(zn, cn, n_hz[b], inv_mel_max);
                float pw = FastExp(2.0f * lm);
                if (n_hz[b] < 3800.0f) { p1_sum += pw; f1_sum += pw * n_hz[b]; }
                else { p2_sum += pw; f2_sum += pw * n_hz[b]; }
            }
            float fc1 = f1_sum / p1_sum; if (fc1 < 700.0f) fc1 = 700.0f; else if (fc1 > 3600.0f) fc1 = 3600.0f;
            float fc2 = f2_sum / p2_sum; if (fc2 < 4000.0f) fc2 = 4000.0f; else if (fc2 > 10000.0f) fc2 = 10000.0f;
            float g1 = Numeric.Sqrt(p1_sum * (1.0f / 6.0f)) * 1.45f;
            float g2 = Numeric.Sqrt(p2_sum * (1.0f / 6.0f)) * 1.45f;

            static void mk_bp(float fc, float Q, out float b0, out float a1, out float a2)
            {
                float sw, cw; FastSinCos(TwoPi * fc * (1.0f / SR), out sw, out cw);
                float al = sw / (2.0f * Q);
                float inv = 1.0f / (1.0f + al);
                b0 = al * inv;
                a1 = (-2.0f * cw) * inv;
                a2 = (1.0f - al) * inv;
            }
            float b0_1, a1_1, a2_1, b0_2, a1_2, a2_2;
            mk_bp(fc1, 1.25f, out b0_1, out a1_1, out a2_1);
            mk_bp(fc2, 1.15f, out b0_2, out a1_2, out a2_2);

            // 3. Render the patch, maintaining pitch interpolation at each frame boundary.
            int patchSamples = (patchEnd - patchStart + 1) * HOP;
            float inversePatchSamples = 1.0f / patchSamples;
            int patchOffset = patchStart * HOP;
            float f = 0, df = 0;
            for (int j = 0; j < patchSamples; j++)
            {
                if (j % HOP == 0)
                {
                    int frame = patchStart + j / HOP;
                    f = PitchHz(logf0[frame]);
                    float nextPitch = PitchHz(logf0[Math.Min(frame + 1, T - 1)]);
                    df = (nextPitch - f) * (1.0f / HOP);
                }
                ph += f * (1.0f / SR);
                if (ph >= 1.0f) ph -= 1.0f;
                float pos = (float)ph * (float)WT_N;
                int i0 = (int)pos & (WT_N - 1);
                int i1 = (i0 + 1) & (WT_N - 1);
                float fr = pos - (float)(int)pos;
                float v_prev = wt_prev[i0] + (wt_prev[i1] - wt_prev[i0]) * fr;
                float v_cur = wt_cur[i0] + (wt_cur[i1] - wt_cur[i0]) * fr;
                float alpha = j * inversePatchSamples;
                float voiced = v_prev + (v_cur - v_prev) * alpha;

                // 32-bit Galois LFSR white noise -> [-1, 1] (RMS = 1/Numeric.Sqrt(3) -> scale *1.732 for unit variance!)
                uint lsb = lfsr & 1u;
                lfsr >>= 1;
                if (lsb != 0) lfsr ^= 0xD0000001u;
                float wn = ((float)(int)lfsr) * (1.73205f / 2147483648.0f);

                float y0_1 = b0_1 * (wn - x2_1) - a1_1 * y1_1 - a2_1 * y2_1;
                x2_1 = x1_1; x1_1 = wn; y2_1 = y1_1; y1_1 = y0_1;

                float y0_2 = b0_2 * (wn - x2_2) - a1_2 * y1_2 - a2_2 * y2_2;
                x2_2 = x1_2; x1_2 = wn; y2_2 = y1_2; y1_2 = y0_2;

                output[patchOffset + j] = voiced + y0_1 * g1 + y0_2 * g2;
                f += df;
            }
            wt_cur.AsSpan().CopyTo(wt_prev);
            patchStart = patchEnd + 1;
        }
        ApplyFadesAndLevel(output, end0, end1);
        pcm = output;
    }

    // ---------------- Tier 1 (APU Direct): 32-sample x 4-bit Wave RAM + 15-bit LFSR Noise (Game Boy / Retro APU!) ----------------
    static void RenderApu(ReadOnlySpan<float> logf0, ReadOnlySpan<float> zh_all, ReadOnlySpan<float> zn_all,
                                int T, int ch, int cn, ReadOnlySpan<float> phase, int n_phase,
                                int end0, int end1, ref float[] pcm)
    {
        const int WT_N = 32;
        float inv_mel_max = 1.0f / FastLog(1.0f + 12000.0f / 700.0f);
        int n_samp = T * HOP;
        float[] output; output = new float[n_samp];

        // 8 retro noise frequency divider steps (1.2 kHz .. 11 kHz)
        float[] N_HZ = { 1200, 1800, 2600, 3600, 4800, 6400, 8200, 10500 };

        // First pass: build DC-centered 32-sample x 4-bit Wave RAM & companded 4-bit hardware volume levels
        float max_v_amp = 1e-4f, max_n_amp = 1e-4f;
        float[] frame_v_amp; float[] frame_n_amp; float[] frame_n_clk;
        float[] wt = new float[WT_N];
        byte[] wave_ram; // T * 32 4-bit samples (0..15)
        frame_v_amp = new float[T]; frame_n_amp = new float[T]; frame_n_clk = new float[T];
        wave_ram = new byte[T * WT_N];

        for (int t = 0; t < T; t++)
        {
            float f_cur = PitchHz(logf0[t]);
            ReadOnlySpan<float> zh = zh_all.Slice(t * ch);
            float h_nyq = 0.45f * (float)SR / f_cur; if (h_nyq < 1.0f) h_nyq = 1.0f;
            // Band-limit strictly below 32-sample Nyquist (< 12 harmonics & < 3.6 kHz) to prevent foldover distortion!
            int n_harm = (int)(3600.0f / f_cur); if (n_harm < 2) n_harm = 2; if (n_harm > 12) n_harm = 12;
            float norm_h = Numeric.Sqrt(2.0f / h_nyq);
            Array.Clear(wt);
            for (int m = 1; m <= n_harm; m++)
            {
                float fh = f_cur * (float)m;
                float amp = FastExp(EvaluateMelDct(zh, ch, fh, inv_mel_max)) * norm_h;
                float gp = 0.0f;
                float bin_f = fh * (1.0f / SR);
                for (int i = 0; i < n_phase && i < 6; i++)
                {
                    float val = phase[i] / (1.0f + (float)(i + 1) * 0.25f);
                    float sv, cv; FastSinCos(TwoPi * (float)(i + 1) * bin_f, out sv, out cv);
                    gp += 2.0f * val * sv;
                }
                float w_step = TwoPi * m * (1.0f / WT_N);
                float sw, cw, s0, c0;
                FastSinCos(w_step, out sw, out cw);
                FastSinCos(gp + 0.16f * (float)(m * (m - 1)), out s0, out c0);
                float cr = c0, sr = s0;
                for (int i = 0; i < WT_N; i++)
                {
                    wt[i] += amp * cr;
                    float ncr = cr * cw - sr * sw; sr = cr * sw + sr * cw; cr = ncr;
                }
            }
            // Remove DC offset before 4-bit quantization
            float mean = 0.0f; for (int i = 0; i < WT_N; i++) mean += wt[i]; mean *= (1.0f / (float)WT_N);
            float pk = 1e-6f;
            for (int i = 0; i < WT_N; i++) { wt[i] -= mean; float a = Numeric.Abs(wt[i]); if (a > pk) pk = a; }
            frame_v_amp[t] = pk;
            if (pk > max_v_amp) max_v_amp = pk;
            // Quantize to authentic 4-bit unsigned Wave RAM (0..15) with soft peak headroom
            Span<byte> wr = wave_ram.AsSpan(t * WT_N);
            float quantizationScale = 7.0f / pk;
            for (int i = 0; i < WT_N; i++)
            {
                int q = (int)(wt[i] * quantizationScale + 8.0f);
                if (q < 0) q = 0; else if (q > 15) q = 15;
                wr[i] = (byte)q;
            }

            // CH4 LFSR Noise: balanced RMS (matches +-1 square LFSR crest factor!) + peak band clock rate
            ReadOnlySpan<float> zn = zn_all.Slice(t * cn);
            float p_tot = 1e-12f, best_p = -1.0f, best_hz = 4800.0f;
            for (int b = 0; b < 8; b++)
            {
                float pw = FastExp(2.0f * EvaluateMelDct(zn, cn, N_HZ[b], inv_mel_max));
                p_tot += pw;
                if (pw > best_p) { best_p = pw; best_hz = N_HZ[b]; }
            }
            float na = Numeric.Sqrt(p_tot * 0.125f) * 0.28f;
            frame_n_amp[t] = na;
            frame_n_clk[t] = best_hz * 2.0f;
            if (na > max_n_amp) max_n_amp = na;
        }

        // Second pass: Hardware-accurate 2-channel APU synthesis + authentic DAC RC output filter
        float ph = 0.0f, n_acc = 0.0f;
        ushort lfsr15 = 0x7FFF;
        float lfsr_out = 1.0f, prev_lfsr = 1.0f, hp_n = 0.0f;
        float gv_cur = 0.0f, gn_cur = 0.0f, dac_lp = 0.0f;
        // Companded 4-bit volume table (quadratic -> smooth quiet syllables without 1-bit crackling!)
        static float quant_vol4(float amp, float max_amp)
        {
            float norm = amp / (max_amp > 1e-6f ? max_amp : 1e-6f);
            if (norm <= 0.0f) return 0.0f;
            int q = (int)(MathF.Sqrt(MathF.Min(norm, 1.0f)) * 15.0f + 0.5f);
            if (q < 0) q = 0; else if (q > 15) q = 15;
            float r = q * (1.0f / 15.0f);
            return (r * r) * max_amp;
        }

        for (int t = 0; t < T; t++)
        {
            float f_cur = PitchHz(logf0[t]);
            float f_nxt = PitchHz(logf0[t + 1 < T ? t + 1 : T - 1]);
            float df = (f_nxt - f_cur) * (1.0f / HOP);
            float f = f_cur;

            float gv_tgt = quant_vol4(frame_v_amp[t], max_v_amp);
            float gn_tgt = quant_vol4(frame_n_amp[t], max_n_amp);
            float n_step = frame_n_clk[t] * (1.0f / SR);
            ReadOnlySpan<byte> wr = wave_ram.AsSpan(t * WT_N);
            ReadOnlySpan<byte> wr_prev = t > 0 ? wave_ram.AsSpan((t - 1) * WT_N) : wr;

            for (int j = 0; j < HOP; j++)
            {
                // Smooth 4-bit register envelope slew (eliminates frame-boundary clicks!)
                gv_cur += 0.04f * (gv_tgt - gv_cur);
                gn_cur += 0.04f * (gn_tgt - gn_cur);

                // CH3: 32-sample x 4-bit Wave RAM with 16-sample crossfade at frame edge
                ph += f * (1.0f / SR);
                if (ph >= 1.0f) ph -= 1.0f;
                int idx = ((int)(ph * WT_N)) & (WT_N - 1);
                float w_now = ((float)wr[idx] - 7.5f) * (1.0f / 7.5f);
                if (j < 16)
                {
                    float w_old = ((float)wr_prev[idx] - 7.5f) * (1.0f / 7.5f);
                    float a = (float)j * (1.0f / 16.0f);
                    w_now = w_old + (w_now - w_old) * a;
                }
                float ch3 = w_now * gv_cur;

                // CH4: 15-bit hardware LFSR + 1-pole coupling HPF (removes muddy DC/low-freq buzz)
                n_acc += n_step;
                while (n_acc >= 1.0f)
                {
                    n_acc -= 1.0f;
                    ushort x = (ushort)((lfsr15 ^ (lfsr15 >> 1)) & 1u);
                    lfsr15 = (ushort)((lfsr15 >> 1) | (x << 14));
                    lfsr_out = (lfsr15 & 1u) != 0 ? -1.0f : 1.0f;
                }
                hp_n = (lfsr_out - prev_lfsr) * 0.5f + 0.72f * hp_n;
                prev_lfsr = lfsr_out;

                // Authentic retro DAC RC low-pass output filter (~6.5 kHz) removes harsh staircase aliasing!
                float mix = ch3 + hp_n * gn_cur;
                dac_lp += 0.58f * (mix - dac_lp);
                output[t * HOP + j] = dac_lp;
                f += df;
            }
        }
        ApplyFadesAndLevel(output, end0, end1);
        pcm = output;
    }
    private static readonly RealFFTPlan HarmonicPlan = CreatePlan(N_FFT_H);
    private static readonly RealFFTPlan NoisePlan = CreatePlan(N_FFT_N);
    private static readonly float[] HarmonicWindow = CreateWindow(N_FFT_H);
    private static readonly float[] NoiseWindow = CreateWindow(N_FFT_N);
    private static readonly float[] HarmonicOutputWindow = ScaleOutputWindow(HarmonicWindow);
    private static readonly float[] NoiseOutputWindow = ScaleOutputWindow(NoiseWindow);

    private static RealFFTPlan CreatePlan(int size)
    {
        var plan = new RealFFTPlan();
        plan.init(size);
        return plan;
    }

    private static float[] CreateWindow(int size)
    {
        var window = new float[size];
        for (int i = 0; i < size; i++)
        {
            FastSinCos(TwoPi * i * (1.0f / size), out _, out float cos);
            window[i] = 0.5f - 0.5f * cos;
        }
        return window;
    }

    private static float[] ScaleOutputWindow(float[] window)
    {
        // At 75% overlap, the squared Hann windows sum to 1.5.
        var scaled = new float[window.Length];
        for (int i = 0; i < window.Length; i++)
            scaled[i] = window[i] * (2.0f / 3.0f);
        return scaled;
    }
}
