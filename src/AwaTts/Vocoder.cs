// Ported from awa-tts (Copyright 2026 awa-tts contributors).
// SPDX-License-Identifier: Apache-2.0
namespace AwaTts;

internal static partial class Engine
{
    static float FastExp(float x)
    {
        if (x < -80.0f) return 0.0f;
        if (x > 80.0f) return 1e35f;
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
        int q = ((int)(long)kd) & 3;
        float r = (x - kd * 1.57079637f) + kd * 4.371139e-8f;
        float r2 = r * r;
        float sv = r * (1.0f + r2 * (-0.16666667f + r2 * (0.00833333f - r2 * 0.0001984127f)));
        float cv = 1.0f + r2 * (-0.5f + r2 * (0.04166667f - r2 * 0.0013888889f));
        if (q == 0) { s_out = sv; c_out = cv; }
        else if (q == 1) { s_out = cv; c_out = -sv; }
        else if (q == 2) { s_out = -sv; c_out = -cv; }
        else { s_out = -cv; c_out = sv; }
    }

    // ---------------- Tier 3 (HQ): Fast Precomputed Real-FFT (N/2-pt Complex) & 24kHz Vocoder ----------------
    private sealed class RealFFTPlan
    {
        private int N, M;
        readonly ushort[] bitrev = new ushort[256];
        readonly float[] tw_r = new float[256]; float[] tw_i = new float[256];
        readonly float[] rtw_r = new float[256]; float[] rtw_i = new float[256];

        public void init(int n)
        {
            N = n; M = n / 2;
            int bits = 0; for (int t = M; t > 1; t >>= 1) bits++;
            for (int i = 0; i < M; i++)
            {
                int r = 0, x = i;
                for (int b = 0; b < bits; b++) { r = (r << 1) | (x & 1); x >>= 1; }
                bitrev[i] = (ushort)r;
            }
            for (int k = 0; k < M; k++)
            {
                double ang = -2.0 * PI * k / (double)M;
                tw_r[k] = (float)Numeric.Cos(ang);
                tw_i[k] = (float)Numeric.Sin(ang);
                double rang = -2.0 * PI * k / (double)N;
                rtw_r[k] = (float)Numeric.Cos(rang);
                rtw_i[k] = (float)Numeric.Sin(rang);
            }
        }

        private void ComplexFft(Span<float> re, Span<float> im, bool inv)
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
            for (int len = 2; len <= M; len <<= 1)
            {
                int half = len >> 1;
                int step = M / len;
                for (int i = 0; i < M; i += len)
                {
                    int tw = 0;
                    for (int j = 0; j < half; j++, tw += step)
                    {
                        float wr = tw_r[tw], wi = inv ? -tw_i[tw] : tw_i[tw];
                        int u = i + j, v = u + half;
                        float tr = re[v] * wr - im[v] * wi;
                        float ti = re[v] * wi + im[v] * wr;
                        re[v] = re[u] - tr; im[v] = im[u] - ti;
                        re[u] += tr; im[u] += ti;
                    }
                }
            }
            if (inv)
            {
                float s = 1.0f / (float)M;
                for (int i = 0; i < M; i++) { re[i] *= s; im[i] *= s; }
            }
        }

        public void Forward(ReadOnlySpan<float> input, Span<float> out_r, Span<float> out_i)
        {
            Span<float> zr = stackalloc float[256]; Span<float> zi = stackalloc float[256];
            for (int k = 0; k < M; k++) { zr[k] = input[2 * k]; zi[k] = input[2 * k + 1]; }
            ComplexFft(zr, zi, false);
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
            zi[0] = 0.5f * (in_r[0] - in_r[M]);
            for (int k = 1; k < M; k++)
            {
                int mk = M - k;
                float er = 0.5f * (in_r[k] + in_r[mk]), ei = 0.5f * (in_i[k] - in_i[mk]);
                float dr = 0.5f * (in_r[k] - in_r[mk]), di = 0.5f * (in_i[k] + in_i[mk]);
                float wr = rtw_r[k], wi = -rtw_i[k];
                float or_ = dr * wr - di * wi, oi = dr * wi + di * wr;
                zr[k] = er - oi; zi[k] = ei + or_;
            }
            ComplexFft(zr, zi, true);
            for (int k = 0; k < M; k++) { output[2 * k] = zr[k]; output[2 * k + 1] = zi[k]; }
        }

        // Compute minimum-phase Hilbert phase ci[0..M] from clamped logmag[0..M] (linear operator!)
        public void GetMinimumPhase(ReadOnlySpan<float> logmag, Span<float> lm_clamped, Span<float> ci_out)
        {
            Span<float> zero = stackalloc float[257]; Span<float> cep = stackalloc float[512]; Span<float> cr = stackalloc float[257];
            for (int k = 0; k <= M; k++)
            {
                float v = logmag[k];
                lm_clamped[k] = v < -14.0f ? -14.0f : (v > 6.0f ? 6.0f : v);
                zero[k] = 0.0f;
            }
            Inverse(lm_clamped, zero, cep);
            for (int k = 1; k < M; k++) cep[k] *= 2.0f;
            for (int k = M + 1; k < N; k++) cep[k] = 0.0f;
            Forward(cep, cr, ci_out);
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
        var plan_h = HarmonicPlan;
        var plan_n = NoisePlan;
        var win_h = HarmonicWindow;
        var win_n = NoiseWindow;

        int n_samp = T * HOP;
        float[] f0_log, pulse, output, acc, wsum, pad;
        f0_log = new float[T]; pulse = new float[n_samp]; output = new float[n_samp];
        for (int t = 0; t < T; t++)
        {
            double hz = 200.0 * Numeric.Exp((double)logf0[t]);
            if (hz < 50.0) hz = 50.0; else if (hz > 1100.0) hz = 1100.0;
            f0_log[t] = (float)Numeric.Log(hz);
        }
        // Exact band-limited glottal pulse with recurrence f *= f_ratio + fast inline sincosf!
        double ph = 0.0;
        for (int t = 0; t < T; t++)
        {
            double a = (double)f0_log[t], b = (double)f0_log[t + 1 < T ? t + 1 : T - 1];
            double f = Numeric.Exp(a);
            double fr = Numeric.Exp((b - a) / (double)HOP);
            for (int j = 0; j < HOP; j++)
            {
                ph += f / (double)SR;
                ph -= Numeric.Floor(ph);
                float th = (float)(2.0 * PI * ph);
                float h = (float)(0.47 * SR / f); if (h < 1.0f) h = 1.0f;
                float nh = (float)Numeric.Floor((double)h);
                float s0, c0, s1, c1, s2, c2;
                FastSinCos(th * 0.5f, out s0, out c0);
                float d = 2.0f * s0;
                FastSinCos((nh + 0.5f) * th, out s1, out c1);
                FastSinCos((nh + 1.0f) * th, out s2, out c2);
                float s = (Numeric.Abs(d) < 1e-6f) ? nh : (s1 / d - 0.5f);
                pulse[t * HOP + j] = (s + (h - nh) * c2) * Numeric.Sqrt(2.0f / h);
                f *= fr;
            }
        }

        // Precompute constant anti-causal glottal phase spectrum ONCE
        float[] extra_ph = new float[N_BINS_H];
        extra_ph.AsSpan().Clear();
        for (int i = 0; i < n_phase; i++)
        {
            double val = (double)phase[i] / (1.0 + (double)(i + 1) / 4.0);
            double step = 2.0 * PI * (double)(i + 1) / (double)N_FFT_H;
            for (int k = 1; k < N_BINS_H - 1; k++) extra_ph[k] += (float)(2.0 * val * Numeric.Sin(step * k));
        }

        // 1. Harmonic OLA (N=512, hop=128): Hilbert-transform linearity cuts minphase FFTs by 50%!
        {
            int nhf = n_samp / 128 + 3;
            int h = N_FFT_H / 2;
            pad = new float[nhf * 128 + N_FFT_H + h]; pad.AsSpan().Clear();
            pulse.AsSpan(0, n_samp).CopyTo(pad.AsSpan(h));
            acc = new float[n_samp + 2 * N_FFT_H]; acc.AsSpan().Clear();
            wsum = new float[n_samp + 2 * N_FFT_H]; wsum.AsSpan().Clear();

            // Cache clamped logmag & Hilbert phase for current & next frame (computed ONCE per frame t!)
            float[] lm_cur = new float[N_BINS_H]; float[] ph_cur = new float[N_BINS_H]; float[] lm_nxt = new float[N_BINS_H]; float[] ph_nxt = new float[N_BINS_H];
            int cur_t = -1, nxt_t = -1;
            float[] xw = new float[N_FFT_H]; float[] xr = new float[N_BINS_H]; float[] xi = new float[N_BINS_H]; float[] hr = new float[N_BINS_H]; float[] hi = new float[N_BINS_H]; float[] yr = new float[N_BINS_H]; float[] yi = new float[N_BINS_H]; float[] yw = new float[N_FFT_H];

            for (int j = 0; j < nhf; j++)
            {
                int s = j < 2 * T - 1 ? j : 2 * T - 1;
                int p = s >> 1, q = ((s + 1) >> 1) < T - 1 ? ((s + 1) >> 1) : T - 1;
                if (p != cur_t)
                {
                    if (p == nxt_t)
                    {
                        lm_nxt.AsSpan().CopyTo(lm_cur);
                        ph_nxt.AsSpan().CopyTo(ph_cur);
                    }
                    else
                    {
                        plan_h.GetMinimumPhase(spec_h.Slice(p * N_BINS_H), lm_cur, ph_cur);
                    }
                    cur_t = p;
                }
                if (q == p)
                {
                    for (int k = 0; k < N_BINS_H; k++)
                    {
                        float g = FastExp(lm_cur[k]);
                        float sv, cv; FastSinCos(ph_cur[k] + extra_ph[k], out sv, out cv);
                        hr[k] = g * cv; hi[k] = (k == 0 || k == h) ? 0.0f : (g * sv);
                    }
                }
                else
                {
                    if (q != nxt_t)
                    {
                        plan_h.GetMinimumPhase(spec_h.Slice(q * N_BINS_H), lm_nxt, ph_nxt);
                        nxt_t = q;
                    }
                    for (int k = 0; k < N_BINS_H; k++)
                    {
                        float g = FastExp(0.5f * (lm_cur[k] + lm_nxt[k]));
                        float sv, cv; FastSinCos(0.5f * (ph_cur[k] + ph_nxt[k]) + extra_ph[k], out sv, out cv);
                        hr[k] = g * cv; hi[k] = (k == 0 || k == h) ? 0.0f : (g * sv);
                    }
                }

                int at = j * 128;
                ReadOnlySpan<float> px = pad.AsSpan(at);
                for (int i = 0; i < N_FFT_H; i++) xw[i] = px[i] * win_h[i];
                plan_h.Forward(xw, xr, xi);
                for (int k = 0; k < N_BINS_H; k++)
                {
                    yr[k] = xr[k] * hr[k] - xi[k] * hi[k];
                    yi[k] = xr[k] * hi[k] + xi[k] * hr[k];
                }
                yi[0] = yi[h] = 0.0f;
                plan_h.Inverse(yr, yi, yw);
                Span<float> pa = acc.AsSpan(at); Span<float> pw = wsum.AsSpan(at);
                for (int i = 0; i < N_FFT_H; i++) { float w = win_h[i]; pa[i] += yw[i] * w; pw[i] += w * w; }
            }
            for (int i = 0; i < n_samp; i++) output[i] = acc[h + i] / (wsum[h + i] > 1e-12f ? wsum[h + i] : 1e-12f);
        }

        // 2. Noise OLA (N=256, hop=64): cache minphase response ONCE per frame t (4x fewer noise filter FFTs!)
        {
            float[] nsrc; nsrc = new float[n_samp];
            ulong st = 0;
            double next_u()
            {
                st += 0x9E3779B97F4A7C15UL;
                ulong z = st;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
                return (double)((z ^ (z >> 31)) >> 11) / (double)(1UL << 53);
            }
            for (int i = 0; i < n_samp; i += 2)
            {
                double u1 = next_u(), u2 = next_u();
                float r = (float)Numeric.Sqrt(-2.0 * Numeric.Log(1.0 - u1 > 1e-16 ? 1.0 - u1 : 1e-16));
                float sv, cv; FastSinCos((float)(2.0 * PI * u2), out sv, out cv);
                nsrc[i] = r * cv;
                if (i + 1 < n_samp) nsrc[i + 1] = r * sv;
            }
            int nnf = n_samp / 64 + 3;
            int h = N_FFT_N / 2;
            pad = new float[nnf * 64 + N_FFT_N + h]; pad.AsSpan().Clear();
            nsrc.AsSpan(0, n_samp).CopyTo(pad.AsSpan(h));
            acc = new float[n_samp + 2 * N_FFT_N]; acc.AsSpan().Clear();
            wsum = new float[n_samp + 2 * N_FFT_N]; wsum.AsSpan().Clear();

            float[] xw = new float[N_FFT_N]; float[] xr = new float[N_BINS_N]; float[] xi = new float[N_BINS_N]; float[] hr = new float[N_BINS_N]; float[] hi = new float[N_BINS_N]; float[] yr = new float[N_BINS_N]; float[] yi = new float[N_BINS_N]; float[] yw = new float[N_FFT_N];
            int prev_pn = -1;
            for (int j = 0; j < nnf; j++)
            {
                int pn = (j < 4 * T - 1 ? j : 4 * T - 1) >> 2;
                if (pn != prev_pn)
                {
                    plan_n.GetMinimumPhaseResponse(spec_n.Slice(pn * N_BINS_N), hr, hi);
                    prev_pn = pn;
                }
                int at = j * 64;
                ReadOnlySpan<float> px = pad.AsSpan(at);
                for (int i = 0; i < N_FFT_N; i++) xw[i] = px[i] * win_n[i];
                plan_n.Forward(xw, xr, xi);
                for (int k = 0; k < N_BINS_N; k++)
                {
                    yr[k] = xr[k] * hr[k] - xi[k] * hi[k];
                    yi[k] = xr[k] * hi[k] + xi[k] * hr[k];
                }
                yi[0] = yi[h] = 0.0f;
                plan_n.Inverse(yr, yi, yw);
                Span<float> pa = acc.AsSpan(at); Span<float> pw = wsum.AsSpan(at);
                for (int i = 0; i < N_FFT_N; i++) { float w = win_n[i]; pa[i] += yw[i] * w; pw[i] += w * w; }
            }
            for (int i = 0; i < n_samp; i++) output[i] += acc[h + i] / (wsum[h + i] > 1e-12f ? wsum[h + i] : 1e-12f);
        }

        ApplyFadesAndLevel(output, end0, end1, ref pcm);
    }
    // ---------------- Zero-FFT Post-Processing (shared by Tier 1 APU & Tier 2 MCU) ----------------
    static void ApplyFadesAndLevel(float[] output, int end0, int end1, ref float[] pcm)
    {
        int n_samp = output.Length;
        double a = end0 * HOP / 4.0; if (a < 1.0) a = 1.0;
        double b = end1 * HOP / 4.0; if (b < 1.0) b = 1.0;
        for (int i = 0; i < n_samp; i++)
        {
            double t1 = ((double)i - a) / a; if (t1 < 0) t1 = 0; else if (t1 > 1) t1 = 1;
            double t2 = ((double)n_samp - b - (double)i) / b; if (t2 < 0) t2 = 0; else if (t2 > 1) t2 = 1;
            output[i] *= (float)((0.5 - 0.5 * Numeric.Cos(PI * t1)) * (0.5 - 0.5 * Numeric.Cos(PI * t2)));
        }
        int nc = n_samp / 480;
        double top = -1e9;
        double[] dbs; dbs = new double[nc];
        for (int c = 0; c < nc; c++)
        {
            double s = 0; for (int k = 0; k < 480; k++) { double v = output[c * 480 + k]; s += v * v; }
            dbs[c] = 10.0 * Numeric.Log10(s / 480.0 + 1e-10);
            if (dbs[c] > top) top = dbs[c];
        }
        double msum = 0; int mcnt = 0;
        for (int c = 0; c < nc; c++) if (dbs[c] > top - 25.0) { msum += dbs[c]; mcnt++; }
        double mean_db = mcnt != 0 ? (msum / mcnt) : -100.0;
        double g = Numeric.Pow(10.0, (-18.0 - mean_db) / 20.0);
        if (g < 0.5) g = 0.5; else if (g > 2.5) g = 2.5;
        float gf = (float)g, pk = 0.0f;
        for (int i = 0; i < n_samp; i++) { output[i] *= gf; float av = Numeric.Abs(output[i]); if (av > pk) pk = av; }
        if (pk > 0.97f) { float sc = 0.97f / pk; for (int i = 0; i < n_samp; i++) output[i] *= sc; }
        pcm = output;
    }

    static float EvaluateMelDct(ReadOnlySpan<float> z, int n_coeff, float hz, float inv_mel_max)
    {
        float th = (Numeric.LogOnePlus(hz / 700.0f) * inv_mel_max) * (float)PI;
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

    // ---------------- Tier 2 (MCU / Zero-FFT): 64-sample 16-bit Wavetable + Dual-SVF LFSR Noise ----------------
    static void RenderMicrocontroller(ReadOnlySpan<float> logf0, ReadOnlySpan<float> zh_all, ReadOnlySpan<float> zn_all,
                                int T, int ch, int cn, ReadOnlySpan<float> phase, int n_phase,
                                int end0, int end1, ref float[] pcm)
    {
        const int WT_N = 64;
        const float TWO_PI = (float)(2.0 * PI);
        float inv_mel_max = (float)(1.0 / Numeric.LogOnePlus(12000.0 / 700.0));
        int n_samp = T * HOP;
        float[] output; output = new float[n_samp];

        // Precompute 12 coarse Mel noise anchor frequencies (600 Hz .. 10800 Hz)
        const int NB = 12;
        float[] n_hz = new float[NB];
        for (int b = 0; b < NB; b++)
        {
            float m = ((float)(b + 1) / (float)(NB + 1)) * (float)Numeric.LogOnePlus(12000.0 / 700.0);
            n_hz[b] = 700.0f * Numeric.ExpMinusOne(m);
        }

        float[] wt_prev = new float[WT_N]; float[] wt_cur = new float[WT_N];
        wt_prev.AsSpan().Clear();
        double ph = 0.0;
        uint lfsr = 0xACE1u;
        // Unconditionally stable Dual RBJ Biquad Bandpass states (Band 1: 0.7-3.8kHz breath, Band 2: 3.8-10.5kHz sibilants)
        float x1_1 = 0, x2_1 = 0, y1_1 = 0, y2_1 = 0;
        float x1_2 = 0, x2_2 = 0, y1_2 = 0, y2_2 = 0;

        for (int t = 0; t < T; t++)
        {
            float f_cur = 200.0f * FastExp(logf0[t]);
            if (f_cur < 50.0f) f_cur = 50.0f; else if (f_cur > 1100.0f) f_cur = 1100.0f;
            float f_nxt = 200.0f * FastExp(logf0[t + 1 < T ? t + 1 : T - 1]);
            if (f_nxt < 50.0f) f_nxt = 50.0f; else if (f_nxt > 1100.0f) f_nxt = 1100.0f;

            // 1. Build 64-sample single-cycle wavetable directly from harmonic Mel-DCT zh (ZERO FFT!)
            ReadOnlySpan<float> zh = zh_all.Slice(t * ch);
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
                float bin_f = fh * ((float)N_FFT_H / (float)SR);
                for (int i = 0; i < n_phase && i < 8; i++)
                {
                    float val = phase[i] / (1.0f + (float)(i + 1) * 0.25f);
                    float sv, cv; FastSinCos(TWO_PI * (float)(i + 1) * bin_f / (float)N_FFT_H, out sv, out cv);
                    gp += 2.0f * val * sv;
                }
                float p_harm = gp + 0.14f * (float)(m * (m - 1));
                float w_step = TWO_PI * (float)m / (float)WT_N;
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
            if (t == 0) wt_cur.AsSpan().CopyTo(wt_prev);

            // 2. Extract 2-band noise energy & centroids -> Unconditionally stable RBJ Biquad Bandpass!
            ReadOnlySpan<float> zn = zn_all.Slice(t * cn);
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
            float g1 = Numeric.Sqrt(p1_sum / 6.0f) * 1.45f;
            float g2 = Numeric.Sqrt(p2_sum / 6.0f) * 1.45f;

            static void mk_bp(float fc, float Q, out float b0, out float a1, out float a2)
            {
                float sw, cw; FastSinCos(TWO_PI * fc / (float)SR, out sw, out cw);
                float al = sw / (2.0f * Q);
                float inv = 1.0f / (1.0f + al);
                b0 = al * inv;
                a1 = (-2.0f * cw) * inv;
                a2 = (1.0f - al) * inv;
            }
            float b0_1, a1_1, a2_1, b0_2, a1_2, a2_2;
            mk_bp(fc1, 1.25f, out b0_1, out a1_1, out a2_1);
            mk_bp(fc2, 1.15f, out b0_2, out a1_2, out a2_2);

            // 3. Render 256 samples: interpolated wavetable + Dual-Biquad LFSR noise!
            float df = (f_nxt - f_cur) / (float)HOP;
            float f = f_cur;
            for (int j = 0; j < HOP; j++)
            {
                ph += (double)f / (double)SR;
                ph -= Numeric.Floor(ph);
                float pos = (float)ph * (float)WT_N;
                int i0 = (int)pos & (WT_N - 1);
                int i1 = (i0 + 1) & (WT_N - 1);
                float fr = pos - (float)(int)pos;
                float v_prev = wt_prev[i0] + (wt_prev[i1] - wt_prev[i0]) * fr;
                float v_cur = wt_cur[i0] + (wt_cur[i1] - wt_cur[i0]) * fr;
                float alpha = (float)j * (1.0f / (float)HOP);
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

                output[t * HOP + j] = voiced + y0_1 * g1 + y0_2 * g2;
                f += df;
            }
            wt_cur.AsSpan().CopyTo(wt_prev);
        }
        ApplyFadesAndLevel(output, end0, end1, ref pcm);
    }

    // ---------------- Tier 1 (APU Direct): 32-sample x 4-bit Wave RAM + 15-bit LFSR Noise (Game Boy / Retro APU!) ----------------
    static void RenderApu(ReadOnlySpan<float> logf0, ReadOnlySpan<float> zh_all, ReadOnlySpan<float> zn_all,
                                int T, int ch, int cn, ReadOnlySpan<float> phase, int n_phase,
                                int end0, int end1, ref float[] pcm)
    {
        const int WT_N = 32;
        const float TWO_PI = (float)(2.0 * PI);
        float inv_mel_max = (float)(1.0 / Numeric.LogOnePlus(12000.0 / 700.0));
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
            float f_cur = 200.0f * FastExp(logf0[t]);
            if (f_cur < 50.0f) f_cur = 50.0f; else if (f_cur > 1100.0f) f_cur = 1100.0f;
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
                float bin_f = fh * ((float)N_FFT_H / (float)SR);
                for (int i = 0; i < n_phase && i < 6; i++)
                {
                    float val = phase[i] / (1.0f + (float)(i + 1) * 0.25f);
                    float sv, cv; FastSinCos(TWO_PI * (float)(i + 1) * bin_f / (float)N_FFT_H, out sv, out cv);
                    gp += 2.0f * val * sv;
                }
                float w_step = TWO_PI * (float)m / (float)WT_N;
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
            for (int i = 0; i < WT_N; i++)
            {
                int q = (int)Numeric.RoundToInteger((wt[i] / pk) * 7.0f + 7.5f);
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
            float na = Numeric.Sqrt(p_tot / 8.0f) * 0.28f;
            frame_n_amp[t] = na;
            frame_n_clk[t] = best_hz * 2.0f;
            if (na > max_n_amp) max_n_amp = na;
        }

        // Second pass: Hardware-accurate 2-channel APU synthesis + authentic DAC RC output filter
        double ph = 0.0, n_acc = 0.0;
        ushort lfsr15 = 0x7FFF;
        float lfsr_out = 1.0f, prev_lfsr = 1.0f, hp_n = 0.0f;
        float gv_cur = 0.0f, gn_cur = 0.0f, dac_lp = 0.0f;
        // Companded 4-bit volume table (quadratic -> smooth quiet syllables without 1-bit crackling!)
        static float quant_vol4(float amp, float max_amp)
        {
            float norm = amp / (max_amp > 1e-6f ? max_amp : 1e-6f);
            if (norm <= 0.0f) return 0.0f;
            int q = (int)Numeric.RoundToInteger(Numeric.Sqrt(norm > 1.0f ? 1.0f : norm) * 15.0f);
            if (q < 0) q = 0; else if (q > 15) q = 15;
            float r = (float)q / 15.0f;
            return (r * r) * max_amp;
        }

        for (int t = 0; t < T; t++)
        {
            float f_cur = 200.0f * FastExp(logf0[t]);
            if (f_cur < 50.0f) f_cur = 50.0f; else if (f_cur > 1100.0f) f_cur = 1100.0f;
            float f_nxt = 200.0f * FastExp(logf0[t + 1 < T ? t + 1 : T - 1]);
            if (f_nxt < 50.0f) f_nxt = 50.0f; else if (f_nxt > 1100.0f) f_nxt = 1100.0f;
            float df = (f_nxt - f_cur) / (float)HOP;
            float f = f_cur;

            float gv_tgt = quant_vol4(frame_v_amp[t], max_v_amp);
            float gn_tgt = quant_vol4(frame_n_amp[t], max_n_amp);
            double n_step = (double)frame_n_clk[t] / (double)SR;
            ReadOnlySpan<byte> wr = wave_ram.AsSpan(t * WT_N);
            ReadOnlySpan<byte> wr_prev = t > 0 ? wave_ram.AsSpan((t - 1) * WT_N) : wr;

            for (int j = 0; j < HOP; j++)
            {
                // Smooth 4-bit register envelope slew (eliminates frame-boundary clicks!)
                gv_cur += 0.04f * (gv_tgt - gv_cur);
                gn_cur += 0.04f * (gn_tgt - gn_cur);

                // CH3: 32-sample x 4-bit Wave RAM with 16-sample crossfade at frame edge
                ph += (double)f / (double)SR;
                ph -= Numeric.Floor(ph);
                int idx = ((int)(ph * (double)WT_N)) & (WT_N - 1);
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
                while (n_acc >= 1.0)
                {
                    n_acc -= 1.0;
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
        ApplyFadesAndLevel(output, end0, end1, ref pcm);
    }
    private static readonly RealFFTPlan HarmonicPlan = CreatePlan(N_FFT_H);
    private static readonly RealFFTPlan NoisePlan = CreatePlan(N_FFT_N);
    private static readonly float[] HarmonicWindow = CreateWindow(N_FFT_H);
    private static readonly float[] NoiseWindow = CreateWindow(N_FFT_N);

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
            window[i] = (float)(0.5 - 0.5 * Math.Cos(2.0 * PI * i / size));
        return window;
    }
}
