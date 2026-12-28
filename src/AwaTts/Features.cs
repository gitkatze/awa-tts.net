// Ported from awa-tts (Copyright 2026 awa-tts contributors).
// SPDX-License-Identifier: Apache-2.0
namespace AwaTts;

internal static partial class Engine
{
    static void BuildArticulatoryFeatures(float[,] art)
    {
        float[,] VP = {
            {0.0f,1.0f,0.0f,0.0f,0.0f}, {1.0f,0.0f,1.0f,0.0f,0.0f}, {1.0f,0.0f,0.0f,1.0f,0.7f},
            {0.0f,0.3f,1.0f,0.0f,0.0f}, {0.0f,0.3f,0.0f,1.0f,1.0f}
        };
        (int id, int v, int man, int pl, float pal)[] CPROPS = [
            (ID_K,0,15,22,0),(ID_G,1,15,22,0),(ID_S,0,16,21,0),(ID_Z,1,16,21,0),(ID_T,0,15,21,0),(ID_D,1,15,21,0),
            (ID_N0,1,18,21,0),(ID_H,0,16,0,0),(ID_B,1,15,20,0),(ID_P,0,15,20,0),(ID_M,1,18,20,0),(ID_Y,1,19,22,1),
            (ID_R,1,19,21,0),(ID_W,1,19,20,0.5f),(ID_F,0,16,20,0),(ID_J,1,17,22,1),(ID_V,1,16,20,0),
            (ID_SH,0,16,22,1),(ID_CH,0,17,22,1),(ID_TS,0,17,21,0),(ID_KY,0,15,22,1),(ID_GY,1,15,22,1),
            (ID_HY,0,16,22,1),(ID_BY,1,15,20,1),(ID_PY,0,15,20,1),(ID_MY,1,18,20,1),(ID_NY,1,18,21,1),
            (ID_RY,1,19,21,1),(ID_FY,0,16,20,1),(ID_TY,0,15,21,1),(ID_DY,1,15,21,1),(ID_KW,0,15,22,0.5f),(ID_GW,1,15,22,0.5f)
        ];
        for (int i = 0; i <= 4; i++) art[i, 0] = 1.0f;
        art[ID_BOS, 1] = 1.0f; art[ID_EOS, 2] = 1.0f; art[ID_SP, 3] = 1.0f;
        art[ID_PAU, 3] = 1.0f; art[ID_Q, 3] = 1.0f; art[ID_Q, 4] = 1.0f; art[ID_EX, 3] = 1.0f; art[ID_EX, 5] = 1.0f;
        for (int v = 0; v < 5; v++)
        {
            art[ID_A + v, 6] = 1.0f; art[ID_A + v, 14] = 1.0f;
            art[ID_UA + v, 6] = 1.0f; art[ID_UA + v, 7] = 1.0f;
            for (int k = 0; k < 5; k++) { art[ID_A + v, 8 + k] = VP[v, k]; art[ID_UA + v, 8 + k] = VP[v, k]; }
        }
        art[ID_N, 13] = 1.0f; art[ID_N, 14] = 1.0f; art[ID_N, 18] = 1.0f; art[ID_N, 22] = 0.5f; art[ID_N, 23] = -1.0f;
        art[ID_CL, 13] = 1.0f; art[ID_CL, 15] = 1.0f; art[ID_CL, 23] = -0.5f;
        foreach (var c in CPROPS)
        {
            art[c.id, 13] = 1.0f; art[c.id, 14] = (float)c.v; art[c.id, c.man] = 1.0f;
            if (c.pl > 0) art[c.id, c.pl] = 1.0f;
            art[c.id, 23] = c.pal;
        }
        for (int i = 0; i < VOCAB; i++)
        {
            float s = 0; for (int j = 0; j < N_ART; j++) s += art[i, j] * art[i, j];
            float nm = Numeric.Sqrt(s);
            if (nm > 1e-6f) for (int j = 0; j < N_ART; j++) art[i, j] /= nm;
        }
    }

    static void ExpandBaseDurations(ReadOnlySpan<float> baseDuration, Span<float> output)
    {
        // CORE_SYMS order: <bos>(0) <eos>(1) <sp>(2) _(3) ?(4) !(5) a..o(6..10) k..cl(11..29) sh(30) ch(31) ts(32) | deltas: 33,34,35
        sbyte[] B0 = {
            2, 0, 1, 2, 2, 3, 4, 5,
            6, 7, 8, 9, 10,  6, 7, 8, 9, 10,
            11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,
            30,31,32, 11,12,18,19,20,21,17,23,25,15,16, 11,12, 0,0,0
        };
        sbyte[] D1 = {
            -1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1, 33,33,33,33,33,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1, 34,34,34,34,34,34,34,34,34,34,34, 35,35, 0,0,0
        };
        for (int i = 0; i < VOCAB; i++) output[i] = baseDuration[B0[i]] + (D1[i] >= 0 ? baseDuration[D1[i]] : 0.0f);
    }

    static void ComputeProsody(List<int> ids, List<int> pit, int L, Span<float> feat)
    {
        feat.Clear();
        float is_q = 0.0f;
        for (int token = 0; token < L; token++) if (ids[token] == ID_Q) is_q = 1.0f;

        int cum_falls = 0, i = 0;
        while (i < L)
        {
            if (is_break_id(ids[i])) { i++; continue; }
            int ps = i;
            while (i < L && !is_break_id(ids[i])) i++;
            int pe = i, plen = pe - ps;
            bool seen_fall = false, had_fall = false;
            for (int idx = 0; idx < plen; idx++)
            {
                int k = ps + idx;
                feat[k * N_PROS + 6] = (plen > 1) ? (float)idx / (float)(plen - 1) : 0.0f;
                feat[k * N_PROS + 7] = Numeric.Exp(-(float)(pe - 1 - k) / 2.0f);
                float ds = (float)cum_falls / 4.0f;
                feat[k * N_PROS + 8] = ds > 1.0f ? 1.0f : ds;
                if (seen_fall && pit[k] == 1) feat[k * N_PROS + 9] = 1.0f;
                if (pit[k] == 3) { seen_fall = true; had_fall = true; }
            }
            if (had_fall) cum_falls++;
            if (pe < L && ids[pe] == ID_PAU) cum_falls = cum_falls > 2 ? cum_falls - 2 : 0;
        }
        float denom = (L > 1) ? (float)(L - 1) : 1.0f;
        for (int k = 0; k < L; k++)
        {
            Span<float> f = feat.Slice(k * N_PROS);
            if (pit[k] >= 0 && pit[k] <= 3) f[pit[k]] = 1.0f;
            f[4] = (float)k / denom;
            f[5] = Numeric.Exp(-(float)(L - 1 - k) / 4.0f);
            f[10] = is_q * (0.2f + 0.8f * Numeric.Exp(-(float)(L - 1 - k) / 5.0f));
            int tok = ids[k], nxt = (k + 1 < L) ? ids[k + 1] : ID_EOS;
            if (is_vowel_id(tok)) f[11] = 1.0f;
            else if (tok == ID_N) f[11] = 0.5f;
            else if (is_vless_v(tok) || tok == ID_CL) f[11] = -0.5f;
            else if (is_break_id(tok)) f[11] = -1.0f;
            if ((is_vowel_id(tok) || tok == ID_N) && is_major_break(nxt)) f[12] = 1.0f;
            if (k >= L - 3 && !is_major_break(tok) && tok != ID_BOS) f[13] = 1.0f;
            if (is_major_break(tok) || tok == ID_BOS) f[14] = 1.0f;
            if (is_aspirated_fric(tok)) f[15] = 1.0f;
            else if (tok == ID_Z || tok == ID_J || tok == ID_V) f[15] = 0.5f;
        }
    }

    // ---------------- 0-Byte Analytic Japanese Physical Spectral Prior (A5V2 754B & A5HF 500B) ----------------
    static void BuildRawSpectralPrior(double[,] sh, double[,] sn)
    {
        double mel_max = Numeric.LogOnePlus(12000.0 / 700.0);
        double hz_to_mn(double hz) => Numeric.LogOnePlus(hz / 700.0) / mel_max;
        double bump(double hz, double c_hz, double bw, double amp)
        {
            double d = (hz_to_mn(hz) - hz_to_mn(c_hz)) / bw;
            return amp * Numeric.Exp(-0.5 * d * d);
        }
        double[] hz_h = new double[64]; double[] mh_n = new double[64]; double[] hz_n = new double[32]; double[] mn_n = new double[32];
        for (int m = 0; m < 64; m++)
        {
            double mel = mel_max * m / 63.0;
            hz_h[m] = 700.0 * Numeric.ExpMinusOne(mel); mh_n[m] = (double)m / 63.0;
        }
        for (int m = 0; m < 32; m++)
        {
            double mel = mel_max * m / 31.0;
            hz_n[m] = 700.0 * Numeric.ExpMinusOne(mel); mn_n[m] = (double)m / 31.0;
        }
        int[] SIL_IDS = { 0, 1, 2, 3, 4, 5, 6, 7, 36 };
        foreach (var id in SIL_IDS) { for (int m = 0; m < 64; m++) sh[id, m] = -5.5; for (int m = 0; m < 32; m++) sn[id, m] = -4.5; }
        double[,] VF = { { 820, 1400, 2850 }, { 320, 2550, 3300 }, { 370, 1450, 2650 }, { 540, 2150, 2950 }, { 520, 980, 2750 } };
        for (int v = 0; v < 5; v++)
        {
            int vid = 8 + v;
            for (int m = 0; m < 64; m++)
            {
                sh[vid, m] = 1.6 - 3.6 * mh_n[m] + bump(hz_h[m], VF[v, 0], 0.065, 2.2) + bump(hz_h[m], VF[v, 1], 0.075, 1.7) + bump(hz_h[m], VF[v, 2], 0.08, 0.9);
                sh[vid + 5, m] = -4.0;
            }
            for (int m = 0; m < 32; m++)
            {
                sn[vid, m] = -1.8 + 0.8 * mn_n[m] + bump(hz_n[m], VF[v, 1], 0.12, 0.7);
                sn[vid + 5, m] = -1.2 + 1.2 * mn_n[m] + bump(hz_n[m], VF[v, 1], 0.12, 1.4) + bump(hz_n[m], VF[v, 2], 0.12, 1.0);
            }
        }
        int[] NAS = { 24, 28, 35, 45, 46 };
        foreach (var id in NAS)
        {
            for (int m = 0; m < 64; m++) sh[id, m] = 1.0 - 4.8 * mh_n[m] + bump(hz_h[m], 300, 0.08, 2.2) + bump(hz_h[m], 1200, 0.10, 0.8);
            for (int m = 0; m < 32; m++) sn[id, m] = -2.8 - 0.5 * mn_n[m];
        }
        int[] LIQ = { 29, 30, 31, 47 };
        foreach (var id in LIQ)
        {
            for (int m = 0; m < 64; m++) sh[id, m] = 0.8 - 3.8 * mh_n[m] + bump(hz_h[m], 420, 0.09, 1.5) + bump(hz_h[m], 1650, 0.11, 1.1);
            for (int m = 0; m < 32; m++) sn[id, m] = -2.2 + 0.3 * mn_n[m];
        }
        int[] VST = { 19, 21, 23, 26, 33, 34, 41, 43, 50, 52 };
        foreach (var id in VST)
        {
            double ff = (id == 21) ? 5200.0 : ((id == 33) ? 3600.0 : 2200.0);
            for (int m = 0; m < 64; m++) sh[id, m] = -0.8 - 4.2 * mh_n[m] + bump(hz_h[m], 280, 0.09, 1.6);
            for (int m = 0; m < 32; m++) sn[id, m] = -1.6 + bump(hz_n[m], ff, 0.14, 1.8);
        }
        int[] UST = { 18, 22, 27, 40, 44, 49, 51 };
        foreach (var id in UST)
        {
            double bf = (id == 18 || id == 40 || id == 51) ? 2600.0 : ((id == 22 || id == 49) ? 4200.0 : 1500.0);
            for (int m = 0; m < 64; m++) sh[id, m] = -4.2;
            for (int m = 0; m < 32; m++) sn[id, m] = -1.4 + bump(hz_n[m], bf, 0.16, 1.8);
        }
        (int id, double cf)[] FRICS = [(20, 6800), (39, 6200), (37, 3800), (38, 4000), (25, 2200), (42, 3200), (32, 2600), (48, 3000)];
        foreach (var fc in FRICS)
        {
            for (int m = 0; m < 64; m++) sh[fc.id, m] = -4.6;
            for (int m = 0; m < 32; m++) sn[fc.id, m] = -1.0 + 1.0 * mn_n[m] + bump(hz_n[m], fc.cf, 0.15, 2.8);
        }
    }

    static void BuildSpectralPrior(int ch, int cn, ref float[] prior_h, ref float[] prior_n)
    {
        static void solve_pinv(int K, int M, ReadOnlySpan<double> B, Span<double> Bpinv)
        {
            double[,] A = new double[32, 64];
            for (int i = 0; i < K; i++)
            {
                for (int j = 0; j < K; j++)
                {
                    double s = 0; for (int m = 0; m < M; m++) s += B[i * M + m] * B[j * M + m];
                    A[i, j] = s;
                    A[i, K + j] = (i == j) ? 1.0 : 0.0;
                }
            }
            for (int i = 0; i < K; i++)
            {
                double piv = A[i, i];
                for (int j = 0; j < 2 * K; j++) A[i, j] /= piv;
                for (int r = 0; r < K; r++) if (r != i)
                {
                    double f = A[r, i];
                    for (int j = 0; j < 2 * K; j++) A[r, j] -= f * A[i, j];
                }
            }
            for (int i = 0; i < K; i++)
                for (int m = 0; m < M; m++)
                {
                    double s = 0; for (int j = 0; j < K; j++) s += A[i, K + j] * B[j * M + m];
                    Bpinv[i * M + m] = s;
                }
        }

        double[] Bh = new double[32 * 64]; double[] Bh_pinv = new double[32 * 64]; double[] Bn = new double[16 * 32]; double[] Bn_pinv = new double[16 * 32];
        for (int m = 0; m < 64; m++)
        {
            double th = ((double)m / 63.0) * PI;
            for (int k = 0; k < ch; k++) Bh[k * 64 + m] = Numeric.Cos((double)k * th);
        }
        for (int m = 0; m < 32; m++)
        {
            double th = ((double)m / 31.0) * PI;
            for (int k = 0; k < cn; k++) Bn[k * 32 + m] = Numeric.Cos((double)k * th);
        }
        solve_pinv(ch, 64, Bh, Bh_pinv);
        solve_pinv(cn, 32, Bn, Bn_pinv);

        double[,] sh = new double[VOCAB, 64]; double[,] sn = new double[VOCAB, 32];
        BuildRawSpectralPrior(sh, sn);

        prior_h = new float[VOCAB * ch]; prior_n = new float[VOCAB * cn];
        for (int k = 0; k < ch; k++)
        {
            double mean = 0;
            for (int id = 0; id < VOCAB; id++)
            {
                double acc = 0; for (int m = 0; m < 64; m++) acc += sh[id, m] * Bh_pinv[k * 64 + m];
                prior_h[id * ch + k] = (float)acc; mean += acc;
            }
            mean /= VOCAB;
            for (int id = 0; id < VOCAB; id++) prior_h[id * ch + k] -= (float)mean;
        }
        for (int k = 0; k < cn; k++)
        {
            double mean = 0;
            for (int id = 0; id < VOCAB; id++)
            {
                double acc = 0; for (int m = 0; m < 32; m++) acc += sn[id, m] * Bn_pinv[k * 32 + m];
                prior_n[id * cn + k] = (float)acc; mean += acc;
            }
            mean /= VOCAB;
            for (int id = 0; id < VOCAB; id++) prior_n[id * cn + k] -= (float)mean;
        }
    }

    static void BuildMelSpectralPrior(ref float[] prior_sh64, ref float[] prior_sn32)
    {
        const int N_ACTIVE_SYMS = 53; // Exact match to Python len(SYMBOLS)
        double[,] sh = new double[VOCAB, 64]; double[,] sn = new double[VOCAB, 32];
        BuildRawSpectralPrior(sh, sn);
        prior_sh64 = new float[VOCAB * 64]; prior_sn32 = new float[VOCAB * 32];
        for (int m = 0; m < 64; m++)
        {
            double mean = 0;
            for (int id = 0; id < N_ACTIVE_SYMS; id++) mean += sh[id, m];
            mean /= (double)N_ACTIVE_SYMS;
            for (int id = 0; id < N_ACTIVE_SYMS; id++) prior_sh64[id * 64 + m] = (float)(sh[id, m] - mean);
        }
        for (int m = 0; m < 32; m++)
        {
            double mean = 0;
            for (int id = 0; id < N_ACTIVE_SYMS; id++) mean += sn[id, m];
            mean /= (double)N_ACTIVE_SYMS;
            for (int id = 0; id < N_ACTIVE_SYMS; id++) prior_sn32[id * 32 + m] = (float)(sn[id, m] - mean);
        }
    }
}
