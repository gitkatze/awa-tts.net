// Ported from awa-tts (Copyright 2026 awa-tts contributors).
// SPDX-License-Identifier: Apache-2.0
namespace AwaTts;

internal static partial class Engine
{
    static void NormalizeRms(Span<float> x, int T, int D)
    {
        for (int t = 0; t < T; t++)
        {
            Span<float> v = x.Slice(t * D);
            float s = 0.0f;
            for (int d = 0; d < D; d++) s += v[d] * v[d];
            float inv = 1.0f / Numeric.Sqrt(s / (float)D + 1.2e-7f);
            for (int d = 0; d < D; d++) v[d] *= inv;
        }
    }

    static void RunConvNeXtStack(Span<float> h, int T, int D, int H, int ksz, int loop_off, int loops, int n_loops,
                          ReadOnlySpan<float> gb, ReadOnlySpan<float> dw, ReadOnlySpan<float> w1, ReadOnlySpan<float> w2)
    {
        float[] r; float[] c; float[] a;
        r = new float[T * D]; c = new float[T * D]; a = new float[H];
        int hk = ksz / 2;
        for (int l = 0; l < loops; l++)
        {
            int dil = 1 << (l % 3);
            ReadOnlySpan<float> g = gb.Slice((loop_off + l) * D);
            ReadOnlySpan<float> b = gb.Slice((n_loops + loop_off + l) * D);
            for (int t = 0; t < T; t++)
            {
                ReadOnlySpan<float> ht = h.Slice(t * D);
                float s = 0.0f;
                for (int d = 0; d < D; d++) s += ht[d] * ht[d];
                float inv = 1.0f / Numeric.Sqrt(s / (float)D + 1.2e-7f);
                Span<float> rt = r.AsSpan(t * D);
                for (int d = 0; d < D; d++) rt[d] = ht[d] * inv * (1.0f + g[d]) + b[d];
            }
            for (int t = 0; t < T; t++)
            {
                Span<float> ct = c.AsSpan(t * D);
                for (int d = 0; d < D; d++)
                {
                    float acc = 0.0f;
                    ReadOnlySpan<float> dwd = dw.Slice(d * ksz);
                    for (int j = 0; j < ksz; j++)
                    {
                        int s = t + (j - hk) * dil;
                        if (s >= 0 && s < T) acc += r[s * D + d] * dwd[j];
                    }
                    ct[d] = acc;
                }
                for (int j = 0; j < H; j++)
                {
                    float acc = 0.0f;
                    for (int d = 0; d < D; d++) acc += ct[d] * w1[d * H + j];
                    a[j] = acc > 0.0f ? acc : 0.0f;
                }
                Span<float> ht = h.Slice(t * D);
                for (int d = 0; d < D; d++)
                {
                    float acc = 0.0f;
                    for (int j = 0; j < H; j++) acc += a[j] * w2[j * D + d];
                    ht[d] += acc;
                }
            }
        }
        NormalizeRms(h, T, D);
    }

    internal static float[]? Synthesize(Model M, string text, VocoderTier tier)
    {
        var ids = new List<int>();
        var pit = new List<int>();
        float[] pcm = [];
        if (!TryGetPhonemes(text, ids, pit)) return null;
        int L = ids.Count, D = M.c.D, nl = M.c.el + M.c.dl;

        float[,] art = new float[VOCAB, N_ART];
        float[] bd56 = new float[VOCAB];
        BuildArticulatoryFeatures(art);
        ExpandBaseDurations(M.base_dur, bd56);
        float[] pros; pros = new float[L * N_PROS];
        ComputeProsody(ids, pit, L, pros);

        // gb_mat = gb_u (2*nl, gb_r) @ gb_v (gb_r, D)
        float[] gb; gb = new float[2 * nl * D];
        for (int i = 0; i < 2 * nl; i++)
            for (int d = 0; d < D; d++)
            {
                float s = 0;
                for (int r = 0; r < M.c.gb_r; r++) s += M.gb_u[i * M.c.gb_r + r] * M.gb_v[r * D + d];
                gb[i * D + d] = s;
            }

        // Encoder input: rn([art[ids], pros] @ in_proj)
        float[] h; h = new float[L * D];
        for (int i = 0; i < L; i++)
        {
            ReadOnlySpan<float> pi = pros.AsSpan(i * N_PROS);
            for (int d = 0; d < D; d++)
            {
                float s = 0;
                for (int j = 0; j < N_ART; j++) s += art[ids[i], j] * M.in_proj[j * D + d];
                for (int j = 0; j < N_PROS; j++) s += pi[j] * M.in_proj[(N_ART + j) * D + d];
                h[i * D + d] = s;
            }
        }
        NormalizeRms(h, L, D);
        if (M.c.sep) RunConvNeXtStack(h, L, D, M.c.eh, M.c.ek, 0, M.c.el, nl, gb, M.edw, M.ew1, M.ew2);
        else RunConvNeXtStack(h, L, D, M.c.dh, M.c.dk, 0, M.c.el, nl, gb, M.dw, M.w1, M.w2);

        // Durations
        int[] dur; int[] end; dur = new int[L]; end = new int[L];
        int T = 0;
        for (int i = 0; i < L; i++)
        {
            float d0 = bd56[ids[i]] + M.durb[0], d1 = M.durb[1];
            for (int d = 0; d < D; d++) { d0 += h[i * D + d] * M.dur_w[d * 2]; d1 += h[i * D + d] * M.dur_w[d * 2 + 1]; }
            for (int j = 0; j < N_PROS; j++) { d0 += pros[i * N_PROS + j] * M.dur_lin[j * 2]; d1 += pros[i * N_PROS + j] * M.dur_lin[j * 2 + 1]; }
            bool on = (ids[i] == 1 || ids[i] == 2 || ids[i] == 4 || ids[i] >= 8 || d1 > 0.0f);
            float c0 = d0 < 0.0f ? 0.0f : (d0 > 6.0f ? 6.0f : d0);
            int di = on ? (int)Numeric.RoundToInteger(Numeric.ExpMinusOne(c0)) : 0;
            if (on && di < 1) di = 1;
            dur[i] = di; T += di; end[i] = T;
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
            for (int off = 0; off < di; off++, cur++)
            {
                ix[cur] = i;
                float rel = ((float)off + 0.5f) / (float)di;
                float edge = (float)(off < di - 1 - off ? off : di - 1 - off);
                if (edge > 8.0f) edge = 8.0f;
                xp[0] = rel; xp[1] = 1.0f - rel; xp[2] = Numeric.LogOnePlus((float)di) * 0.25f; xp[3] = edge * 0.125f;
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
        if (M.c.sep) RunConvNeXtStack(hd, T, D, M.c.dh, M.c.dk, M.c.el, M.c.dl, nl, gb, M.ddw, M.dw1, M.dw2);
        else RunConvNeXtStack(hd, T, D, M.c.dh, M.c.dk, M.c.el, M.c.dl, nl, gb, M.dw, M.w1, M.w2);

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
            float v = (x > 20.0f) ? x : Numeric.LogOnePlus(Numeric.Exp(x));
            return v < 0.15f ? 0.15f : (v > 5.0f ? 5.0f : v);
        }
        float tf = softplus_clamp(M.f0_tau[0]), tb = softplus_clamp(M.f0_tau[1]);
        Span<float> kern = stackalloc float[11]; float ksum = 0;
        for (int k = 0; k < 5; k++) { kern[k] = Numeric.Exp(-(float)(5 - k) / tf); ksum += kern[k]; }
        kern[5] = 1.0f; ksum += 1.0f;
        for (int k = 0; k < 5; k++) { kern[6 + k] = Numeric.Exp(-(float)(k + 1) / tb); ksum += kern[6 + k]; }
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

        int ch = M.c.ch, cn = M.c.cn;
        float[] COART_K = { 0.10f, 0.22f, 0.36f, 0.22f, 0.10f };
        if (tier == VocoderTier.HighQuality)
        {
            // Tier 3 (HQ): 0-byte Mel-DCT projection -> float32 log-magnitude spectra (spec_h: T x 257, spec_n: T x 129)
            float[] spec_h; float[] spec_n;
            spec_h = new float[T * N_BINS_H]; spec_n = new float[T * N_BINS_N];
            double mel_max = Numeric.LogOnePlus(12000.0 / 700.0);
            float[] zh = new float[32]; float[] zn = new float[16];
            if (M.has_coart_prior)
            {
                // A5HF (500 B): 5-tap coarticulated Mel-64/Mel-32 prior + Mel-DCT residual -> linear interp to 257/129 bins
                float[] Bh64 = new float[32 * 64]; float[] Bn32 = new float[16 * 32];
                for (int m = 0; m < 64; m++)
                {
                    double th = ((double)m / 63.0) * PI;
                    for (int k = 0; k < ch; k++) Bh64[k * 64 + m] = (float)Numeric.Cos((double)k * th);
                }
                for (int m = 0; m < 32; m++)
                {
                    double th = ((double)m / 31.0) * PI;
                    for (int k = 0; k < cn; k++) Bn32[k * 32 + m] = (float)Numeric.Cos((double)k * th);
                }
                int[] hi0 = new int[N_BINS_H]; int[] ni0 = new int[N_BINS_N];
                float[] hfr = new float[N_BINS_H]; float[] nfr = new float[N_BINS_N];
                for (int b = 0; b < N_BINS_H; b++)
                {
                    double u = (Numeric.LogOnePlus((12000.0 * b / (N_BINS_H - 1)) / 700.0) / mel_max) * 63.0;
                    int idx = (int)u; if (idx > 62) idx = 62;
                    hi0[b] = idx; hfr[b] = (float)(u - (double)idx);
                }
                for (int b = 0; b < N_BINS_N; b++)
                {
                    double u = (Numeric.LogOnePlus((12000.0 * b / (N_BINS_N - 1)) / 700.0) / mel_max) * 31.0;
                    int idx = (int)u; if (idx > 30) idx = 30;
                    ni0[b] = idx; nfr[b] = (float)(u - (double)idx);
                }
                float[] sh64 = new float[64]; float[] sn32 = new float[32];
                Span<int> fids = stackalloc int[5];
                for (int t = 0; t < T; t++)
                {
                    ReadOnlySpan<float> hdt = hd.AsSpan(t * D);
                    for (int k = 0; k < ch; k++)
                    {
                        float s = 0; for (int d = 0; d < D; d++) s += hdt[d] * M.out_v[d * ch + k];
                        float sc = (k == 0) ? 3.0f : (1.5f / (1.0f + 0.25f * (float)k));
                        zh[k] = s * sc + M.mcep_mean[k];
                    }
                    for (int k = 0; k < cn; k++)
                    {
                        float s = 0; for (int d = 0; d < D; d++) s += hdt[d] * M.out_n[d * cn + k];
                        float sc = (k == 0) ? 2.5f : (1.2f / (1.0f + 0.28f * (float)k));
                        zn[k] = s * sc + M.mcep_mean[ch + k];
                    }
                    for (int o = -2; o <= 2; o++)
                    {
                        int s = t + o; if (s < 0) s = 0; else if (s >= T) s = T - 1;
                        fids[o + 2] = ids[ix[s]];
                    }
                    for (int m = 0; m < 64; m++)
                    {
                        float p = 0;
                        for (int o = 0; o < 5; o++) p += COART_K[o] * M.prior_sh64[fids[o] * 64 + m];
                        float r = 0;
                        for (int k = 0; k < ch; k++) r += zh[k] * Bh64[k * 64 + m];
                        sh64[m] = M.alpha_prior[0] * p + r;
                    }
                    for (int m = 0; m < 32; m++)
                    {
                        float p = 0;
                        for (int o = 0; o < 5; o++) p += COART_K[o] * M.prior_sn32[fids[o] * 32 + m];
                        float r = 0;
                        for (int k = 0; k < cn; k++) r += zn[k] * Bn32[k * 32 + m];
                        sn32[m] = M.alpha_prior[1] * p + r;
                    }
                    Span<float> sh = spec_h.AsSpan((int)t * N_BINS_H);
                    for (int b = 0; b < N_BINS_H; b++)
                    {
                        int i0 = hi0[b]; sh[b] = sh64[i0] * (1.0f - hfr[b]) + sh64[i0 + 1] * hfr[b];
                    }
                    Span<float> sn = spec_n.AsSpan((int)t * N_BINS_N);
                    for (int b = 0; b < N_BINS_N; b++)
                    {
                        int j0 = ni0[b]; sn[b] = sn32[j0] * (1.0f - nfr[b]) + sn32[j0 + 1] * nfr[b];
                    }
                }
            }
            else
            {
                float[] Bh; float[] Bn;
                Bh = new float[ch * N_BINS_H]; Bn = new float[cn * N_BINS_N];
                for (int b = 0; b < N_BINS_H; b++)
                {
                    double th = (Numeric.LogOnePlus((12000.0 * b / (N_BINS_H - 1)) / 700.0) / mel_max) * PI;
                    for (int k = 0; k < ch; k++) Bh[k * N_BINS_H + b] = (float)Numeric.Cos((double)k * th);
                }
                for (int b = 0; b < N_BINS_N; b++)
                {
                    double th = (Numeric.LogOnePlus((12000.0 * b / (N_BINS_N - 1)) / 700.0) / mel_max) * PI;
                    for (int k = 0; k < cn; k++) Bn[k * N_BINS_N + b] = (float)Numeric.Cos((double)k * th);
                }
                for (int t = 0; t < T; t++)
                {
                    ReadOnlySpan<float> hdt = hd.AsSpan(t * D);
                    int fid = ids[ix[t]];
                    for (int k = 0; k < ch; k++)
                    {
                        float s = 0; for (int d = 0; d < D; d++) s += hdt[d] * M.out_v[d * ch + k];
                        float sc = (k == 0) ? 3.0f : (1.5f / (1.0f + 0.25f * (float)k));
                        zh[k] = s * sc + M.mcep_mean[k] + (M.has_prior ? M.alpha_prior[0] * M.prior_h[fid * ch + k] : 0.0f);
                    }
                    for (int k = 0; k < cn; k++)
                    {
                        float s = 0; for (int d = 0; d < D; d++) s += hdt[d] * M.out_n[d * cn + k];
                        float sc = (k == 0) ? 2.5f : (1.2f / (1.0f + 0.28f * (float)k));
                        zn[k] = s * sc + M.mcep_mean[ch + k] + (M.has_prior ? M.alpha_prior[1] * M.prior_n[fid * cn + k] : 0.0f);
                    }
                    Span<float> sh = spec_h.AsSpan((int)t * N_BINS_H);
                    sh[..N_BINS_H].Clear();
                    for (int k = 0; k < ch; k++)
                    {
                        float z = zh[k]; ReadOnlySpan<float> bk = Bh.AsSpan(k * N_BINS_H);
                        for (int b = 0; b < N_BINS_H; b++) sh[b] += z * bk[b];
                    }
                    Span<float> sn = spec_n.AsSpan((int)t * N_BINS_N);
                    sn[..N_BINS_N].Clear();
                    for (int k = 0; k < cn; k++)
                    {
                        float z = zn[k]; ReadOnlySpan<float> bk = Bn.AsSpan(k * N_BINS_N);
                        for (int b = 0; b < N_BINS_N; b++) sn[b] += z * bk[b];
                    }
                }
            }
            RenderHighQuality(f0, spec_h, spec_n, T, M.glottal_phase, M.c.n_phase, dur[0], dur[L - 1], ref pcm);
        }
        else
        {
            // Tier 1 (APU) & Tier 2 (MCU): ZERO FFT, ZERO 257-bin spectrum expansion! Pass compact (zh, zn) directly!
            float[] zh_all; float[] zn_all;
            zh_all = new float[T * ch]; zn_all = new float[T * cn];
            Span<int> fids = stackalloc int[5];
            for (int t = 0; t < T; t++)
            {
                ReadOnlySpan<float> hdt = hd.AsSpan(t * D);
                int fid = ids[ix[t]];
                Span<float> zh = zh_all.AsSpan(t * ch);
                Span<float> zn = zn_all.AsSpan(t * cn);
                if (M.has_coart_prior)
                {
                    for (int o = -2; o <= 2; o++)
                    {
                        int s = t + o; if (s < 0) s = 0; else if (s >= T) s = T - 1;
                        fids[o + 2] = ids[ix[s]];
                    }
                }
                for (int k = 0; k < ch; k++)
                {
                    float s = 0; for (int d = 0; d < D; d++) s += hdt[d] * M.out_v[d * ch + k];
                    float sc = (k == 0) ? 3.0f : (1.5f / (1.0f + 0.25f * (float)k));
                    float pr = 0.0f;
                    if (M.has_coart_prior)
                    {
                        for (int o = 0; o < 5; o++) pr += COART_K[o] * M.prior_h[fids[o] * ch + k];
                        pr *= M.alpha_prior[0];
                    }
                    else if (M.has_prior) pr = M.alpha_prior[0] * M.prior_h[fid * ch + k];
                    zh[k] = s * sc + M.mcep_mean[k] + pr;
                }
                for (int k = 0; k < cn; k++)
                {
                    float s = 0; for (int d = 0; d < D; d++) s += hdt[d] * M.out_n[d * cn + k];
                    float sc = (k == 0) ? 2.5f : (1.2f / (1.0f + 0.28f * (float)k));
                    float pr = 0.0f;
                    if (M.has_coart_prior)
                    {
                        for (int o = 0; o < 5; o++) pr += COART_K[o] * M.prior_n[fids[o] * cn + k];
                        pr *= M.alpha_prior[1];
                    }
                    else if (M.has_prior) pr = M.alpha_prior[1] * M.prior_n[fid * cn + k];
                    zn[k] = s * sc + M.mcep_mean[ch + k] + pr;
                }
            }
            if (tier == VocoderTier.Microcontroller) RenderMicrocontroller(f0, zh_all, zn_all, T, ch, cn, M.glottal_phase, M.c.n_phase, dur[0], dur[L - 1], ref pcm);
            else RenderApu(f0, zh_all, zn_all, T, ch, cn, M.glottal_phase, M.c.n_phase, dur[0], dur[L - 1], ref pcm);
        }
        return pcm;
    }
}
