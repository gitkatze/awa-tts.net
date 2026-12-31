// Ported from awa-tts (Copyright 2026 awa-tts contributors).
// SPDX-License-Identifier: Apache-2.0
namespace AwaTts;

internal static partial class Engine
{
    internal readonly record struct ArchCfg(bool sep, int D, int eh, int dh, int el, int dl, int ek, int dk, int gb_r, int ch, int cn, int n_phase);
    private readonly record struct HfCfg(bool tied, int D, int H, int art_r, int pr_r);
    private readonly record struct TDesc(float[] dst, int d0, int d1, int d2, int dim);
    private readonly record struct GroupTensor(float[] dst, int d0, int d1, int d2, int grp, int dim);

    internal sealed partial class Model
    {
        internal ArchCfg c;
        internal bool has_prior = false;
        internal bool has_coart_prior = false;
        internal bool has_spring_prior;
        internal float[] durb = new float[2];
        internal float f0_bias;
        internal float[] f0_tau = new float[2];
        internal float[] alpha_prior = new float[2];
        internal float[] alpha_pros = new float[2];
        internal float[] mcep_mean = new float[40];
        internal float[] glottal_phase = new float[16];
        internal float[] f0_lin = new float[N_PROS * 3];
        internal float[] dur_lin = new float[N_PROS * 2];
        internal float[] base_dur = new float[N_BASE];
        internal float[] in_proj = [];
        internal float[] dw = [];
        internal float[] w1 = [];
        internal float[] w2 = [];
        internal float[] edw = [];
        internal float[] ew1 = [];
        internal float[] ew2 = [];
        internal float[] ddw = [];
        internal float[] dw1 = [];
        internal float[] dw2 = [];
        internal float[] gb_u = [];
        internal float[] gb_v = [];
        internal float[] pos = [];
        internal float[] out_v = [];
        internal float[] out_n = [];
        internal float[] dur_w = [];
        internal float[] f0_h = [];
        internal float[] f0_d = [];
        internal float[] prior_h = [];
        internal float[] prior_n = [];
        internal float[] prior_sh64 = [];
        internal float[] prior_sn32 = [];

        public bool Load(ReadOnlySpan<byte> data)
        {
            if (!LoadWeights(data)) return false;
            PrepareInference();
            return true;
        }

        private bool LoadWeights(ReadOnlySpan<byte> data)
        {
            int sz = data.Length;
            if (sz < 32) return false;
            has_prior = false; has_coart_prior = false;
            has_spring_prior = false;
            alpha_prior[0] = alpha_prior[1] = 0.0f;
            alpha_pros[0] = alpha_pros[1] = 0.0f;

            if (data[..3].SequenceEqual("A26"u8)) return LoadA26(data);

            bool is_fn = data[..4].SequenceEqual("K2FN"u8);
            bool is_v2 = data[..4].SequenceEqual("K2V2"u8);
            bool is_a5 = data[..4].SequenceEqual("A5V2"u8);
            bool is_hf = data[..4].SequenceEqual("A5HF"u8);
            if (!is_fn && !is_v2 && !is_a5 && !is_hf) return false;
            int aid = data[4];
            if (aid < 0 || aid >= 3) return false;

            if (is_hf) return LoadHopfield(data, aid);
            if (is_a5) return LoadCompact(data, aid);

            ArchCfg[] FN_CFG = [
                new(false, 24, 52, 52, 4, 8, 7, 7, 6, 24, 12, 16), // S1_20kb_dense_d24
                new(true,  22, 28, 48, 4, 8, 5, 7, 6, 24, 12, 16), // S2_20kb_sep_d22
                new(false, 22, 42, 42, 4, 8, 7, 7, 5, 22, 12, 16), // S3_15kb_dense_d22
            ];
            ArchCfg[] V2_CFG = [
                new(false, 24, 52, 52, 4, 8, 7, 7, 6, 24, 12, 8),  // M1_20kb_dense_d24
                new(false, 26, 60, 60, 4, 8, 7, 7, 7, 24, 12, 8),  // M2_20kb_shared_d26
                new(true,  22, 28, 48, 4, 8, 5, 7, 6, 24, 12, 8),  // M3_20kb_sep_d22
            ];
            c = is_fn ? FN_CFG[aid] : V2_CFG[aid];

            int at = 5;
            durb[0] = ReadHalfParameter(ReadModelUInt16(data, ref at));
            durb[1] = ReadHalfParameter(ReadModelUInt16(data, ref at));
            f0_bias = ReadHalfParameter(ReadModelUInt16(data, ref at));
            f0_tau[0] = (float)(sbyte)data[at++] * (4.0f / 127.0f);
            f0_tau[1] = (float)(sbyte)data[at++] * (4.0f / 127.0f);
            ReadScaledInt8(data, ref at, mcep_mean, c.ch + c.cn);
            ReadScaledInt8(data, ref at, glottal_phase, c.n_phase);
            ReadScaledInt8(data, ref at, f0_lin, N_PROS * 3);
            ReadScaledInt8(data, ref at, dur_lin, N_PROS * 2);

            // Tensor descriptor list input exact export_bytes order
            int D = c.D, eh = c.eh, dh = c.dh, nl = c.el + c.dl;
            in_proj = new float[(N_ART + N_PROS) * D];
            gb_u = new float[nl * 2 * c.gb_r]; gb_v = new float[c.gb_r * D]; pos = new float[4 * D];
            out_v = new float[D * c.ch]; out_n = new float[D * c.cn];
            dur_w = new float[D * 2]; f0_h = new float[D * 3]; f0_d = new float[D];
            var ts = new List<TDesc>();
            ts.Add(new(base_dur, N_BASE, 1, 1, -1));
            ts.Add(new(in_proj, N_ART + N_PROS, D, 1, 0));
            if (c.sep)
            {
                edw = new float[D * c.ek]; ew1 = new float[D * eh]; ew2 = new float[eh * D];
                ddw = new float[D * c.dk]; dw1 = new float[D * dh]; dw2 = new float[dh * D];
                ts.Add(new(edw, D, 1, c.ek, 2)); ts.Add(new(ew1, D, eh, 1, -1)); ts.Add(new(ew2, eh, D, 1, 0));
                ts.Add(new(ddw, D, 1, c.dk, 2)); ts.Add(new(dw1, D, dh, 1, -1)); ts.Add(new(dw2, dh, D, 1, 0));
            }
            else
            {
                dw = new float[D * c.dk]; w1 = new float[D * dh]; w2 = new float[dh * D];
                ts.Add(new(dw, D, 1, c.dk, 2)); ts.Add(new(w1, D, dh, 1, -1)); ts.Add(new(w2, dh, D, 1, 0));
            }
            ts.Add(new(gb_u, nl * 2, c.gb_r, 1, -1)); ts.Add(new(gb_v, c.gb_r, D, 1, -1));
            ts.Add(new(pos, 4, D, 1, -1));
            ts.Add(new(out_v, D, c.ch, 1, 0)); ts.Add(new(out_n, D, c.cn, 1, 0));
            ts.Add(new(dur_w, D, 2, 1, 0)); ts.Add(new(f0_h, D, 3, 1, 0)); ts.Add(new(f0_d, D, 1, 1, -1));

            // Read per-tensor / per-channel int8 log_steps
            var sc_off = new List<int>();
            var scales = new List<float>();
            int n_syms = 0;
            for (int t = 0; t < ts.Count; t++)
            {
                sc_off.Add(scales.Count);
                int nsc = (ts[t].dim < 0) ? 1 : (ts[t].dim == 0 ? ts[t].d1 * ts[t].d2 : ts[t].d0 * ts[t].d1);
                for (int k = 0; k < nsc; k++) scales.Add(Numeric.Exp((float)(sbyte)data[at++] * LOG_STEP_B));
                n_syms += ts[t].d0 * ts[t].d1 * ts[t].d2;
            }
            byte p0_b = data[at++], beta_b = data[at++];
            long[] cdf = new long[N_SYM + 1];
            BuildWeightCdf(p0_b, beta_b, cdf);
            short[] syms; syms = new short[n_syms];
            if (at == sz) return false;
            DecodeWeights(data[at..], n_syms, cdf, syms);

            int sp = 0;
            for (int t = 0; t < ts.Count; t++)
            {
                TDesc td = ts[t];
                ReadOnlySpan<float> sc = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(scales)[sc_off[t]..];
                int cnt = td.d0 * td.d1 * td.d2;
                for (int idx = 0; idx < cnt; idx++)
                {
                    float s;
                    if (td.dim < 0) s = sc[0];
                    else if (td.dim == 0) s = sc[idx % (td.d1 * td.d2)];
                    else s = sc[idx / td.d2]; // dim == 2 -> (d0, 1, d2) -> channel idx / d2
                    td.dst[idx] = (float)syms[sp++] * s;
                }
            }
            return true;
        }

        private bool LoadHopfield(ReadOnlySpan<byte> data, int aid)
        {
            int sz = data.Length;
            HfCfg[] HF_CFG = [
                new(true,  16, 28, 5, 3), // O1_tied_d16_h28
                new(true,  14, 24, 5, 3), // O2_tied_d14_h24 (500 B flagship!)
                new(false, 12, 16, 5, 3), // O3_untied_d12_h16 (502 B)
            ];
            HfCfg hc = HF_CFG[aid];
            c = new(false, hc.D, hc.H, hc.H, 4, 8, 7, 7, 6, 18, 10, 12);
            int at = 5;
            durb[0] = ReadHalfParameter(ReadModelUInt16(data, ref at));
            durb[1] = ReadHalfParameter(ReadModelUInt16(data, ref at));
            f0_bias = ReadHalfParameter(ReadModelUInt16(data, ref at));
            float[] mcep_dc = { ReadHalfParameter(ReadModelUInt16(data, ref at)), ReadHalfParameter(ReadModelUInt16(data, ref at)) };
            f0_tau[0] = (float)(sbyte)data[at++] * (4.0f / 127.0f);
            f0_tau[1] = (float)(sbyte)data[at++] * (4.0f / 127.0f);
            alpha_prior[0] = (float)(sbyte)data[at++] * (1.5f / 127.0f);
            alpha_prior[1] = (float)(sbyte)data[at++] * (1.5f / 127.0f);
            if (alpha_prior[0] < -1.5f) alpha_prior[0] = -1.5f; else if (alpha_prior[0] > 1.5f) alpha_prior[0] = 1.5f;
            if (alpha_prior[1] < -1.5f) alpha_prior[1] = -1.5f; else if (alpha_prior[1] > 1.5f) alpha_prior[1] = 1.5f;
            alpha_pros[0] = (float)(sbyte)data[at++] * (2.0f / 127.0f);
            alpha_pros[1] = (float)(sbyte)data[at++] * (2.0f / 127.0f);
            if (alpha_pros[0] < -2.0f) alpha_pros[0] = -2.0f; else if (alpha_pros[0] > 2.0f) alpha_pros[0] = 2.0f;
            if (alpha_pros[1] < -2.0f) alpha_pros[1] = -2.0f; else if (alpha_pros[1] > 2.0f) alpha_pros[1] = 2.0f;
            float psc = ReadHalfParameter(ReadModelUInt16(data, ref at));
            for (int i = 0; i < 12; i += 2)
            {
                byte b = data[at++];
                glottal_phase[i] = (float)((int)(b & 0x0F) - 8) * psc;
                glottal_phase[i + 1] = (float)((int)((b >> 4) & 0x0F) - 8) * psc;
            }

            int D = c.D, H = c.dh, nl = c.el + c.dl, art_r = hc.art_r, pr_r = hc.pr_r;
            float[] mcep_ac; float[] film_w; float[] art_u; float[] art_v; float[] pros_u; float[] pros_v;
            mcep_ac = new float[c.ch + c.cn];
            dw = new float[D * c.dk]; film_w = new float[3 * 2 * D]; pos = new float[4 * D];
            dur_w = new float[D * 2]; f0_h = new float[D * 3]; f0_d = new float[D];
            float[] ffn_s = hc.tied ? new float[H] : [];
            art_u = new float[N_ART * art_r]; art_v = new float[art_r * D];
            pros_u = new float[N_PROS * pr_r]; pros_v = new float[pr_r * D];
            w1 = new float[D * H]; w2 = new float[H * D];
            out_v = new float[D * c.ch]; out_n = new float[D * c.cn];

            var ts = new List<GroupTensor>();
            // Group 0 (dense heads)
            ts.Add(new(mcep_ac, c.ch + c.cn, 1, 1, 0, -1));
            ts.Add(new(f0_lin, N_PROS, 3, 1, 0, -1));
            ts.Add(new(dw, D, 1, c.dk, 0, -1));
            ts.Add(new(film_w, 3, 2 * D, 1, 0, -1));
            ts.Add(new(pos, 4, D, 1, 0, -1));
            ts.Add(new(dur_w, D, 2, 1, 0, -1));
            ts.Add(new(f0_h, D, 3, 1, 0, -1));
            ts.Add(new(f0_d, D, 1, 1, 0, -1));
            if (hc.tied) ts.Add(new(ffn_s, H, 1, 1, 0, -1));
            // Group 1 (5-bit sparse matrices)
            ts.Add(new(art_u, N_ART, art_r, 1, 1, -1));
            ts.Add(new(art_v, art_r, D, 1, 1, -1));
            ts.Add(new(pros_u, N_PROS, pr_r, 1, 1, -1));
            ts.Add(new(pros_v, pr_r, D, 1, 1, -1));
            ts.Add(new(w1, D, H, 1, 1, -1));
            if (!hc.tied) ts.Add(new(w2, H, D, 1, 1, -1));
            ts.Add(new(out_v, D, c.ch, 1, 1, 0)); // 4-bit delta-packed per-channel scales!
            ts.Add(new(out_n, D, c.cn, 1, 1, -1));

            var sc_off = new List<int>();
            var scales = new List<float>();
            int[] n_syms = { 0, 0 };
            for (int t = 0; t < ts.Count; t++)
            {
                sc_off.Add(scales.Count);
                if (ts[t].dim < 0)
                {
                    scales.Add(Numeric.Exp((float)(sbyte)data[at++] * LOG_STEP_B));
                }
                else
                {
                    // 4-bit delta-packed per-channel log_steps (1B baseDuration + ch/2 B nibbles)
                    int baseDuration = (int)(sbyte)data[at++];
                    int nch = ts[t].d1 * ts[t].d2;
                    for (int i = 0; i < nch; i += 2)
                    {
                        byte b = data[at++];
                        scales.Add(Numeric.Exp((float)(baseDuration + (int)(b & 0x0F) - 8) * LOG_STEP_B));
                        scales.Add(Numeric.Exp((float)(baseDuration + (int)((b >> 4) & 0x0F) - 8) * LOG_STEP_B));
                    }
                }
                n_syms[ts[t].grp] += ts[t].d0 * ts[t].d1 * ts[t].d2;
            }
            byte p0_0 = data[at++], b_0 = data[at++], p0_1 = data[at++], b_1 = data[at++];
            int len0 = ReadModelUInt16(data, ref at);
            if (len0 == 0 || len0 >= sz - at) return false;
            long[] cdf0 = new long[N_SYM + 1]; long[] cdf1 = new long[N_SYM + 1];
            BuildWeightCdf(p0_0, b_0, cdf0); BuildWeightCdf(p0_1, b_1, cdf1);
            short[] syms0; short[] syms1;
            syms0 = new short[n_syms[0]]; syms1 = new short[n_syms[1]];
            DecodeWeights(data.Slice(at, len0), n_syms[0], cdf0, syms0);
            DecodeWeights(data[(at + len0)..], n_syms[1], cdf1, syms1);

            int[] sp = { 0, 0 };
            for (int t = 0; t < ts.Count; t++)
            {
                GroupTensor td = ts[t];
                ReadOnlySpan<float> sc = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(scales)[sc_off[t]..];
                ReadOnlySpan<short> sy = (td.grp == 0) ? syms0 : syms1;
                int cnt = td.d0 * td.d1 * td.d2;
                for (int idx = 0; idx < cnt; idx++)
                {
                    float s = (td.dim < 0) ? sc[0] : sc[idx % (td.d1 * td.d2)];
                    td.dst[idx] = (float)sy[sp[td.grp]++] * s;
                }
            }

            // Load-time folding -> ZERO extra branches input RunConvNeXtStack() & encoder input!
            // 1. Fold [art_u @ art_v; pros_u @ pros_v] into in_proj ((24+16) x D)
            in_proj = new float[(N_ART + N_PROS) * D];
            for (int i = 0; i < N_ART; i++)
                for (int d = 0; d < D; d++)
                {
                    float s = 0; for (int r = 0; r < art_r; r++) s += art_u[i * art_r + r] * art_v[r * D + d];
                    in_proj[i * D + d] = s;
                }
            for (int i = 0; i < N_PROS; i++)
                for (int d = 0; d < D; d++)
                {
                    float s = 0; for (int r = 0; r < pr_r; r++) s += pros_u[i * pr_r + r] * pros_v[r * D + d];
                    in_proj[(N_ART + i) * D + d] = s;
                }
            // 2. Fold Tied-Sign Hopfield FFN (ffn_s * w1^T) into w2 (H x D)
            if (hc.tied)
            {
                for (int j = 0; j < H; j++)
                    for (int d = 0; d < D; d++)
                        w2[j * D + d] = ffn_s[j] * w1[d * H + j];
            }
            FoldChebyshevFilm(nl, D, film_w);
            FoldDurationPrior();
            FoldMelMean(mcep_ac, mcep_dc);
            BuildMelSpectralPrior(ref prior_sh64, ref prior_sn32);
            BuildSpectralPrior(c.ch, c.cn, ref prior_h, ref prior_n);
            has_coart_prior = true;
            return true;
        }

        private void FoldChebyshevFilm(int nl, int D, ReadOnlySpan<float> film_w)
        {
            // Fold 0-byte Chebyshev L_emb (12x3) & film_w (3x2D) into gb_u (24x6) & gb_v (6xD)
            gb_u = new float[nl * 2 * 6];
            gb_v = new float[6 * D];
            for (int l = 0; l < nl; l++)
            {
                float tv = -1.0f + 2.0f * (float)l / (float)(nl - 1);
                float c0 = 1.0f, c1 = tv, c2 = 2.0f * tv * tv - 1.0f;
                gb_u[l * 6 + 0] = c0; gb_u[l * 6 + 1] = c1; gb_u[l * 6 + 2] = c2;
                gb_u[(nl + l) * 6 + 3] = c0; gb_u[(nl + l) * 6 + 4] = c1; gb_u[(nl + l) * 6 + 5] = c2;
            }
            for (int r = 0; r < 3; r++)
                for (int d = 0; d < D; d++)
                {
                    gb_v[r * D + d] = film_w[r * (2 * D) + d];
                    gb_v[(3 + r) * D + d] = film_w[r * (2 * D) + D + d];
                }
        }

        private void FoldDurationPrior()
        {
            // Fold 0-byte duration prior & pre-pause hold into base_dur & dur_lin
            for (int i = 0; i < N_BASE; i++) base_dur[i] = -0.60f;
            base_dur[0] = base_dur[1] = 1.05f;
            base_dur[2] = -0.20f;
            base_dur[3] = base_dur[4] = base_dur[5] = 1.70f;
            for (int v = 6; v <= 10; v++) base_dur[v] = 0.60f;
            base_dur[13] = base_dur[18] = base_dur[25] = -0.48f;
            base_dur[30] = base_dur[31] = base_dur[32] = -0.48f;
            base_dur[28] = base_dur[29] = 0.35f;
            base_dur[33] = -0.20f; base_dur[34] = 0.0f; base_dur[35] = 0.0f;
            dur_lin.AsSpan().Clear();
            dur_lin[12 * 2 + 0] = alpha_pros[1];
        }

        private void FoldMelMean(ReadOnlySpan<float> mcep_ac, ReadOnlySpan<float> mcep_dc)
        {
            // Fold mcep_ac * scale_mu + mcep_dc into mcep_mean
            for (int k = 0; k < c.ch; k++)
            {
                float sc = (k == 0) ? 3.0f : (1.5f / (1.0f + 0.25f * (float)k));
                mcep_mean[k] = mcep_ac[k] * sc + (k == 0 ? mcep_dc[0] : 0.0f);
            }
            for (int k = 0; k < c.cn; k++)
            {
                float sc = (k == 0) ? 2.5f : (1.2f / (1.0f + 0.28f * (float)k));
                mcep_mean[c.ch + k] = mcep_ac[c.ch + k] * sc + (k == 0 ? mcep_dc[1] : 0.0f);
            }
        }

        private bool LoadCompact(ReadOnlySpan<byte> data, int aid)
        {
            int sz = data.Length;
            ArchCfg[] A5_CFG = [
                new(false, 12, 20, 20, 4, 8, 7, 7, 3, 18, 10, 12), // B1_512b_opt_d12 (507 B)
                new(false, 14, 24, 24, 4, 8, 7, 7, 4, 20, 10, 12), // B2_640b_opt_d14 (638 B)
                new(false, 16, 28, 28, 4, 8, 7, 7, 4, 20, 12, 12), // B3_768b_opt_d16 (754 B)
            ];
            c = A5_CFG[aid];
            int at = 5;
            durb[0] = ReadHalfParameter(ReadModelUInt16(data, ref at));
            durb[1] = ReadHalfParameter(ReadModelUInt16(data, ref at));
            f0_bias = ReadHalfParameter(ReadModelUInt16(data, ref at));
            float[] mcep_dc = { ReadHalfParameter(ReadModelUInt16(data, ref at)), ReadHalfParameter(ReadModelUInt16(data, ref at)) };
            f0_tau[0] = (float)(sbyte)data[at++] * (4.0f / 127.0f);
            f0_tau[1] = (float)(sbyte)data[at++] * (4.0f / 127.0f);
            alpha_prior[0] = (float)(sbyte)data[at++] * (1.5f / 127.0f);
            alpha_prior[1] = (float)(sbyte)data[at++] * (1.5f / 127.0f);
            if (alpha_prior[0] < -1.5f) alpha_prior[0] = -1.5f; else if (alpha_prior[0] > 1.5f) alpha_prior[0] = 1.5f;
            if (alpha_prior[1] < -1.5f) alpha_prior[1] = -1.5f; else if (alpha_prior[1] > 1.5f) alpha_prior[1] = 1.5f;
            float psc = ReadHalfParameter(ReadModelUInt16(data, ref at));
            for (int i = 0; i < 12; i += 2)
            {
                byte b = data[at++];
                glottal_phase[i] = (float)((int)(b & 0x0F) - 8) * psc;
                glottal_phase[i + 1] = (float)((int)((b >> 4) & 0x0F) - 8) * psc;
            }

            int D = c.D, H = c.dh, nl = c.el + c.dl, pr_r = 4;
            float[] mcep_ac; float[] art_proj; float[] pros_u; float[] pros_v;
            mcep_ac = new float[c.ch + c.cn];
            dw = new float[D * c.dk]; w1 = new float[D * H]; w2 = new float[H * D];
            gb_u = new float[nl * 2 * c.gb_r]; gb_v = new float[c.gb_r * D]; pos = new float[4 * D];
            dur_w = new float[D * 2]; f0_h = new float[D * 3]; f0_d = new float[D];
            art_proj = new float[N_ART * D]; pros_u = new float[N_PROS * pr_r]; pros_v = new float[pr_r * D];
            out_v = new float[D * c.ch]; out_n = new float[D * c.cn];

            var ts = new List<GroupTensor>();
            // Group 0 (dense heads)
            ts.Add(new(mcep_ac, c.ch + c.cn, 1, 1, 0, -1));
            ts.Add(new(base_dur, N_BASE, 1, 1, 0, -1));
            ts.Add(new(f0_lin, N_PROS, 3, 1, 0, -1));
            ts.Add(new(dur_lin, N_PROS, 2, 1, 0, -1));
            ts.Add(new(dw, D, 1, c.dk, 0, -1));
            ts.Add(new(gb_u, nl * 2, c.gb_r, 1, 0, -1));
            ts.Add(new(gb_v, c.gb_r, D, 1, 0, -1));
            ts.Add(new(pos, 4, D, 1, 0, -1));
            ts.Add(new(dur_w, D, 2, 1, 0, -1));
            ts.Add(new(f0_h, D, 3, 1, 0, -1));
            ts.Add(new(f0_d, D, 1, 1, 0, -1));
            // Group 1 (sparse matrices)
            ts.Add(new(art_proj, N_ART, D, 1, 1, -1));
            ts.Add(new(pros_u, N_PROS, pr_r, 1, 1, -1));
            ts.Add(new(pros_v, pr_r, D, 1, 1, -1));
            ts.Add(new(w1, D, H, 1, 1, -1));
            ts.Add(new(w2, H, D, 1, 1, -1));
            ts.Add(new(out_v, D, c.ch, 1, 1, 0));
            ts.Add(new(out_n, D, c.cn, 1, 1, -1));

            var sc_off = new List<int>();
            var scales = new List<float>();
            int[] n_syms = { 0, 0 };
            for (int t = 0; t < ts.Count; t++)
            {
                sc_off.Add(scales.Count);
                int nsc = (ts[t].dim < 0) ? 1 : (ts[t].d1 * ts[t].d2);
                for (int k = 0; k < nsc; k++) scales.Add(Numeric.Exp((float)(sbyte)data[at++] * LOG_STEP_B));
                n_syms[ts[t].grp] += ts[t].d0 * ts[t].d1 * ts[t].d2;
            }
            byte p0_0 = data[at++], b_0 = data[at++], p0_1 = data[at++], b_1 = data[at++];
            int len0 = ReadModelUInt16(data, ref at);
            if (len0 == 0 || len0 >= sz - at) return false;
            long[] cdf0 = new long[N_SYM + 1]; long[] cdf1 = new long[N_SYM + 1];
            BuildWeightCdf(p0_0, b_0, cdf0); BuildWeightCdf(p0_1, b_1, cdf1);
            short[] syms0; short[] syms1;
            syms0 = new short[n_syms[0]]; syms1 = new short[n_syms[1]];
            DecodeWeights(data.Slice(at, len0), n_syms[0], cdf0, syms0);
            DecodeWeights(data[(at + len0)..], n_syms[1], cdf1, syms1);

            int[] sp = { 0, 0 };
            for (int t = 0; t < ts.Count; t++)
            {
                GroupTensor td = ts[t];
                ReadOnlySpan<float> sc = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(scales)[sc_off[t]..];
                ReadOnlySpan<short> sy = (td.grp == 0) ? syms0 : syms1;
                int cnt = td.d0 * td.d1 * td.d2;
                for (int idx = 0; idx < cnt; idx++)
                {
                    float s = (td.dim < 0) ? sc[0] : sc[idx % (td.d1 * td.d2)];
                    td.dst[idx] = (float)sy[sp[td.grp]++] * s;
                }
            }
            // Fold [art_proj; pros_u @ pros_v] into in_proj (zero runtime branch!)
            in_proj = new float[(N_ART + N_PROS) * D];
            art_proj.AsSpan().CopyTo(in_proj);
            for (int i = 0; i < N_PROS; i++)
                for (int d = 0; d < D; d++)
                {
                    float s = 0; for (int r = 0; r < pr_r; r++) s += pros_u[i * pr_r + r] * pros_v[r * D + d];
                    in_proj[(N_ART + i) * D + d] = s;
                }
            // Fold mcep_ac * scale_mu + mcep_dc into mcep_mean
            for (int k = 0; k < c.ch; k++)
            {
                float sc = (k == 0) ? 3.0f : (1.5f / (1.0f + 0.25f * (float)k));
                mcep_mean[k] = mcep_ac[k] * sc + (k == 0 ? mcep_dc[0] : 0.0f);
            }
            for (int k = 0; k < c.cn; k++)
            {
                float sc = (k == 0) ? 2.5f : (1.2f / (1.0f + 0.28f * (float)k));
                mcep_mean[c.ch + k] = mcep_ac[c.ch + k] * sc + (k == 0 ? mcep_dc[1] : 0.0f);
            }
            BuildSpectralPrior(c.ch, c.cn, ref prior_h, ref prior_n);
            has_prior = true;
            return true;
        }
    }

    static void ReadScaledInt8(ReadOnlySpan<byte> b, ref int at, Span<float> output, int cnt)
    {
        float sc = ReadHalfParameter(ReadModelUInt16(b, ref at));
        for (int i = 0; i < cnt; i++) output[i] = (float)(sbyte)b[at + i] * sc;
        at += cnt;
    }

    // ---------------- Exact 30-Line Arithmetic / Range Decoder ----------------
    static void BuildWeightCdf(byte p0_b, byte beta_b, Span<long> cdf)
    {
        double p0 = 0.05 + (p0_b / 255.0) * 0.90;
        double beta = 0.15 + (beta_b / 255.0) * 2.50;
        Span<double> w = stackalloc double[N_SYM]; double wsum = 0.0;
        for (int i = 0; i < N_SYM; i++)
        {
            int k = i - QMAX;
            w[i] = (k == 0) ? 0.0 : Numeric.Exp(-beta * Numeric.Abs(k));
            wsum += w[i];
        }
        Span<long> counts = stackalloc long[N_SYM]; long csum = 0;
        for (int i = 0; i < N_SYM; i++)
        {
            double p = (i == QMAX) ? p0 : (1.0 - p0) * (w[i] / wsum);
            long c = (long)Numeric.RoundToInteger(p * (CDF_TOT - N_SYM));
            if (c < 1) c = 1;
            counts[i] = c;
            csum += c;
        }
        counts[QMAX] += CDF_TOT - csum;
        if (counts[QMAX] < 1)
        {
            int best = 0;
            csum = 0;
            for (int i = 0; i < N_SYM; i++)
            {
                if (counts[i] < 1) counts[i] = 1;
                csum += counts[i];
                if (counts[i] > counts[best]) best = i;
            }
            counts[best] += CDF_TOT - csum;
        }
        cdf[0] = 0;
        for (int i = 0; i < N_SYM; i++) cdf[i + 1] = cdf[i] + counts[i];
    }

    static void DecodeWeights(ReadOnlySpan<byte> buf, int n_syms, ReadOnlySpan<long> cdf, Span<short> output,
        ReadOnlySpan<long> nonzeroContext = default)
    {
        const long TOP = 1L << 30, HALF = 1L << 29, QTR = 1L << 28;
        int bi = 0;
        long val = 0;
        for (int i = 0; i < 30; i++) val = (val << 1) | NextBit(buf, ref bi);
        long lo = 0, hi = TOP - 1;
        for (int i = 0; i < n_syms; i++)
        {
            ReadOnlySpan<long> context = !nonzeroContext.IsEmpty && i > 0 && output[i - 1] != 0
                ? nonzeroContext
                : cdf;
            long rng = hi - lo + 1;
            long scaled = (val - lo + 1) * CDF_TOT - 1;
            int l = 0, r = N_SYM - 1;
            while (l < r)
            {
                int mid = (l + r + 1) >> 1;
                if (context[mid] * rng <= scaled) l = mid; else r = mid - 1;
            }
            output[i] = (short)(l - QMAX);
            hi = lo + ((rng * context[l + 1]) >> CDF_BITS) - 1;
            lo = lo + ((rng * context[l]) >> CDF_BITS);
            for (; ; )
            {
                if (hi < HALF)
                {
                }
                else if (lo >= HALF)
                {
                    val -= HALF; lo -= HALF; hi -= HALF;
                }
                else if (lo >= QTR && hi < 3 * QTR)
                {
                    val -= QTR; lo -= QTR; hi -= QTR;
                }
                else break;
                lo <<= 1;
                hi = (hi << 1) | 1;
                val = (val << 1) | NextBit(buf, ref bi);
            }
        }
    }

    private static uint NextBit(ReadOnlySpan<byte> bytes, ref int bitIndex)
    {
        int index = bitIndex++;
        return (index >> 3) < bytes.Length ? (uint)(bytes[index >> 3] >> (7 - (index & 7))) & 1u : 0;
    }

    private static ushort ReadModelUInt16(ReadOnlySpan<byte> bytes, ref int offset)
    {
        ushort value = System.Buffers.Binary.BinaryPrimitives.ReadUInt16LittleEndian(bytes[offset..]);
        offset += 2;
        return value;
    }

    private static float ReadHalfParameter(ushort bits)
    {
        float value = (float)BitConverter.UInt16BitsToHalf(bits);
        if (!float.IsFinite(value))
            throw new InvalidDataException("The voice model contains a non-finite parameter.");
        return value;
    }
}
