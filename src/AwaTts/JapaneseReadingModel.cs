// Ported from awa-tts (Copyright 2026 awa-tts contributors).
// SPDX-License-Identifier: Apache-2.0
namespace AwaTts;

/// <summary>Offline Japanese reading and pitch-accent conversion using an AG2U model.</summary>
public sealed partial class JapaneseReadingModel
{
    public JapaneseReadingModel(ReadOnlySpan<byte> model)
    {
        try
        {
            if (!DecodeModel(model))
                throw new InvalidDataException("Unsupported or malformed AG2U reading model.");
        }
        catch (Exception ex) when (ex is IndexOutOfRangeException or ArgumentOutOfRangeException)
        {
            throw new InvalidDataException("Malformed AG2U reading model.", ex);
        }
    }

    public static JapaneseReadingModel Load(string path) => new(File.ReadAllBytes(path));

    const int N_KANA = 92;
    const int CDF_TOT = 16384;
    static uint kana_id_to_cp(int id) { return id == 91 ? 0x30FCu : (0x30A0u + (uint)id); }

    static void BuildCdfFromWeights(ReadOnlySpan<double> w, int n, Span<long> cdf)
    {
        double tot = 0; for (int i = 0; i < n; i++) tot += w[i];
        long[] f; f = new long[n];
        long s = 0; int best = 0;
        for (int i = 0; i < n; i++)
        {
            long c = (tot > 0) ? (long)Numeric.RoundToInteger(w[i] / tot * (CDF_TOT - n)) : 1;
            if (c < 1) c = 1;
            f[i] = c; s += c;
            if (c > f[best]) best = i;
        }
        f[best] += CDF_TOT - s;
        if (f[best] < 1)
        {
            s = 0;
            for (int i = 0; i < n; i++) { if (f[i] < 1) f[i] = 1; s += f[i]; if (f[i] > f[best]) best = i; }
            f[best] += CDF_TOT - s;
        }
        cdf[0] = 0;
        for (int i = 0; i < n; i++) cdf[i + 1] = cdf[i] + f[i];
    }
    static void BuildCdfFromBytes(ReadOnlySpan<byte> q, int n, Span<long> cdf)
    {
        double[] w; w = new double[n];
        for (int i = 0; i < n; i++) w[i] = (double)q[i] * (double)q[i];
        BuildCdfFromWeights(w, n, cdf);
    }

    private ref struct ArithDec
    {
        ReadOnlySpan<byte> buf;
        int bi, nb;
        long lo, hi, val;
        internal void init(ReadOnlySpan<byte> b, int len)
        {
            buf = b; bi = 0; nb = len * 8; lo = 0; hi = (1L << 30) - 1; val = 0;
            for (int i = 0; i < 30; i++) val = (val << 1) | (uint)next_bit();
        }
        long next_bit()
        {
            if (bi < nb) { int bit = (buf[bi >> 3] >> (7 - (bi & 7))) & 1; bi++; return bit; }
            return 0;
        }
        internal int decode(ReadOnlySpan<long> cdf, int ns)
        {
            const long HALF = 1L << 29, QTR = 1L << 28;
            long rng = hi - lo + 1;
            long sc = ((val - lo + 1) * CDF_TOT - 1) / rng;
            int l = 0, r = ns - 1;
            while (l < r) { int mid = (l + r + 1) >> 1; if (cdf[mid] <= sc) l = mid; else r = mid - 1; }
            hi = lo + (rng * cdf[l + 1]) / CDF_TOT - 1;
            lo = lo + (rng * cdf[l]) / CDF_TOT;
            for (; ; )
            {
                if (hi < HALF) { }
                else if (lo >= HALF) { val -= HALF; lo -= HALF; hi -= HALF; }
                else if (lo >= QTR && hi < 3 * QTR) { val -= QTR; lo -= QTR; hi -= QTR; }
                else break;
                lo <<= 1; hi = (hi << 1) | 1; val = (val << 1) | (uint)next_bit();
            }
            return l;
        }
    }

    static uint GetContextKey(int tag, uint cp_p, uint cp_c, uint cp_n)
    {
        ulong h = (ulong)tag * 0x9E3779B97F4A7C15UL
                   + (ulong)(cp_p + 1) * 0xBF58476D1CE4E5B9UL
                   + (ulong)(cp_c + 1) * 0x94D049BB133111EBUL
                   + (ulong)(cp_n + 1) * 0x517CC1B727220A95UL;
        h ^= h >> 30; h *= 0xBF58476D1CE4E5B9UL;
        h ^= h >> 27; h *= 0x94D049BB133111EBUL;
        h ^= h >> 31;
        return (uint)(h & 0xFFFFu);
    }

    private ref struct BitReader
    {
        ReadOnlySpan<byte> d;
        int bi, nb;
        internal void init(ReadOnlySpan<byte> p, int len) { d = p; bi = 0; nb = len * 8; }
        int ReadBit() { if (bi < nb) { int b = (d[bi >> 3] >> (7 - (bi & 7))) & 1; bi++; return b; } return 0; }
        internal uint ReadBits(int n) { uint v = 0; for (int i = 0; i < n; i++) v = (v << 1) | (uint)ReadBit(); return v; }
        internal void ReadGolombRice(int cnt, int k, uint base_off, uint[] output)
        {

            int prev = -1;
            for (int i = 0; i < cnt; i++)
            {
                int q = 0; while (ReadBit() == 1) q++;
                int r = (int)ReadBits(k);
                prev += 1 + ((q << k) | r);
                output[i] = (uint)prev + base_off;
            }
        }
    }

    uint[] cps = [], ov2_keys = [], ov3_keys = [], ac_keys = [];
    readonly List<uint> r_buf = [];
    byte[] k_nc = [], ov3_vals = [], ac_vals = [];
    int[] k_off = [], r_off = [], r_len = [];
    ushort[] k_rids = [];

    bool DecodeModel(ReadOnlySpan<byte> dp)
    {
        if (dp.Length < 160 || !dp[..4].SequenceEqual("AG2U"u8)) return false;
        int at = 4;
        int n_k = ReadUInt16(dp, ref at);
        int[] ns = { ReadUInt16(dp, ref at), ReadUInt16(dp, ref at), ReadUInt16(dp, ref at), ReadUInt16(dp, ref at) };
        int n_suf = ReadUInt16(dp, ref at), n_rid = ReadUInt16(dp, ref at);
        int[] n_ib = new int[4]; n_ib[0] = ReadUInt16(dp, ref at); n_ib[1] = ReadUInt16(dp, ref at); n_ib[2] = ReadUInt16(dp, ref at);
        n_ib[3] = n_rid - n_ib[0] - n_ib[1] - n_ib[2];
        int n_ov2 = ReadUInt16(dp, ref at), n_ov3 = ReadUInt16(dp, ref at), n_ac = ReadUInt16(dp, ref at), n_gr = ReadUInt16(dp, ref at);
        _ = ReadUInt16(dp, ref at);
        int k_cp = dp[at++], k_ov2 = dp[at++], k_ov3 = dp[at++], k_ac = dp[at++];

        ReadOnlySpan<byte> pr_q = dp[at..]; at += 8;
        ReadOnlySpan<byte> sf_q = dp[at..]; at += N_KANA;
        ReadOnlySpan<byte> nc_q = dp[at..]; at += 4;
        ReadOnlySpan<byte> tr_q = dp[at..]; at += 4;
        ReadOnlySpan<byte> gr_p = dp[at..]; at += n_gr;

        if (n_gr >= dp.Length - (at - n_gr) || n_ib[3] < 0 || n_k == 0 || n_rid < n_k
        || n_rid > 4 * n_k || k_cp > 16 || k_ov2 > 16 || k_ov3 > 16 || k_ac > 16)
            return false;
        var br = new BitReader();
        br.init(gr_p[..n_gr], n_gr);
        cps = new uint[n_k]; br.ReadGolombRice(n_k, k_cp, 0x4E00u, cps);
        ov2_keys = new uint[n_ov2]; br.ReadGolombRice(n_ov2, k_ov2, 0u, ov2_keys);
        ov3_keys = new uint[n_ov3]; br.ReadGolombRice(n_ov3, k_ov3, 0u, ov3_keys);
        ov3_vals = new byte[n_ov3]; for (int i = 0; i < n_ov3; i++) ov3_vals[i] = (byte)br.ReadBits(2);
        ac_keys = new uint[n_ac]; br.ReadGolombRice(n_ac, k_ac, 0u, ac_keys);
        ac_vals = new byte[n_ac]; for (int i = 0; i < n_ac; i++) ac_vals[i] = (byte)br.ReadBits(3);

        long[] pr_cdf = new long[9]; long[] sf_cdf = new long[N_KANA + 1]; long[] nc_cdf = new long[5]; long[] tr_cdf = new long[5];
        BuildCdfFromBytes(pr_q, 8, pr_cdf);
        BuildCdfFromBytes(sf_q, N_KANA, sf_cdf);
        BuildCdfFromBytes(nc_q, 4, nc_cdf);
        BuildCdfFromBytes(tr_q, 4, tr_cdf);
        long[][] tcdf = new long[4][];
        for (int t = 0; t < 4; t++)
        {
            int sz_t = ns[t] > 0 ? ns[t] : 1;
            tcdf[t] = new long[sz_t + 1];
            double[] o; o = new double[sz_t]; for (int i = 0; i < sz_t; i++) o[i] = 1.0;
            BuildCdfFromWeights(o, sz_t, tcdf[t]);
        }

        var ad = new ArithDec(); ad.init(dp[at..], dp.Length - at);
        int n_rv = ns[0] + ns[1] + ns[2] + ns[3];
        int[] pref_s; int[] suf_s;
        pref_s = new int[n_rv]; suf_s = new int[n_suf];
        for (int i = 0; i < n_rv; i++) pref_s[i] = ad.decode(pr_cdf, 8);
        for (int i = 0; i < n_suf; i++) suf_s[i] = ad.decode(sf_cdf, N_KANA);

        r_off = new int[n_rv]; r_len = new int[n_rv];
        int si = 0, pi = 0;
        for (int t = 0; t < 4; t++)
        {
            int prev_off = 0, prev_len = 0;
            for (int k = 0; k < ns[t]; k++, pi++)
            {
                int p = pref_s[pi]; if (p > prev_len) p = prev_len;
                r_off[pi] = r_buf.Count;
                for (int j = 0; j < p; j++) r_buf.Add(r_buf[prev_off + j]);
                while (si < n_suf && suf_s[si] != 0) r_buf.Add(kana_id_to_cp(suf_s[si++]));
                si++;
                r_len[pi] = r_buf.Count - r_off[pi];
                prev_off = r_off[pi]; prev_len = r_len[pi];
            }
        }
        k_nc = new byte[n_k]; k_off = new int[n_k];
        for (int i = 0; i < n_k; i++) k_nc[i] = (byte)(ad.decode(nc_cdf, 4) + 1);
        byte[] tr_s; tr_s = new byte[n_rid];
        for (int i = 0; i < n_rid; i++) tr_s[i] = (byte)ad.decode(tr_cdf, 4);
        ushort[][] ib = new ushort[4][];
        for (int t = 0; t < 4; t++)
        {
            ib[t] = new ushort[n_ib[t]];
            int sz_t = ns[t] > 0 ? ns[t] : 1;
            for (int i = 0; i < n_ib[t]; i++) ib[t][i] = (ushort)ad.decode(tcdf[t], sz_t);
        }
        int[] offs = { 0, ns[0], ns[0] + ns[1], ns[0] + ns[1] + ns[2] };
        int[] ptrs = { 0, 0, 0, 0 };
        k_rids = new ushort[n_rid];
        int ri = 0;
        for (int i = 0; i < n_k; i++)
        {
            k_off[i] = ri;
            for (int j = 0; j < k_nc[i]; j++)
            {
                int t = tr_s[ri];
                k_rids[ri] = (ushort)(offs[t] + ib[t][ptrs[t]++]);
                ri++;
            }
        }
        return ri == n_rid && si == n_suf;
    }

    private static ushort ReadUInt16(ReadOnlySpan<byte> data, ref int offset)
    {
        ushort value = System.Buffers.Binary.BinaryPrimitives.ReadUInt16LittleEndian(data[offset..]);
        offset += 2;
        return value;
    }
}
