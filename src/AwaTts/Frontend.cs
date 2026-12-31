// Ported from awa-tts (Copyright 2026 awa-tts contributors).
// SPDX-License-Identifier: Apache-2.0
using System.Text;

namespace AwaTts;

internal static partial class Engine
{
    const int VOCAB = 56;
    const int N_BASE = 36;
    const int N_ART = 24;
    const int N_PROS = 16;
    const int QMAX = 15;
    const int N_SYM = 31;
    const int CDF_BITS = 14;
    const int CDF_TOT = 1 << CDF_BITS;
    const float LOG_STEP_B = 0.038f;
    const int SR = 24000;
    const int HOP = 256;
    const int N_FFT_H = 512;
    const int N_BINS_H = 257;
    const int N_FFT_N = 256;
    const int N_BINS_N = 129;
    const double PI = 3.14159265358979323846;

    const int ID_PAD = 0, ID_BOS = 1, ID_EOS = 2, ID_SP = 3, ID_UNK = 4, ID_PAU = 5, ID_Q = 6, ID_EX = 7, ID_A = 8, ID_I = 9, ID_U = 10, ID_E = 11, ID_O = 12,
    ID_UA = 13, ID_UI = 14, ID_UU = 15, ID_UE = 16, ID_UO = 17,
    ID_K = 18, ID_G = 19, ID_S = 20, ID_Z = 21, ID_T = 22, ID_D = 23, ID_N0 = 24, ID_H = 25, ID_B = 26, ID_P = 27,
    ID_M = 28, ID_Y = 29, ID_R = 30, ID_W = 31, ID_F = 32, ID_J = 33, ID_V = 34, ID_N = 35, ID_CL = 36,
    ID_SH = 37, ID_CH = 38, ID_TS = 39, ID_KY = 40, ID_GY = 41, ID_HY = 42, ID_BY = 43, ID_PY = 44,
    ID_MY = 45, ID_NY = 46, ID_RY = 47, ID_FY = 48, ID_TY = 49, ID_DY = 50, ID_KW = 51, ID_GW = 52;


    static bool is_vowel_id(int id) { return id >= ID_A && id <= ID_O; }
    static bool is_vless_v(int id) { return id >= ID_UA && id <= ID_UO; }
    static bool is_break_id(int id) { return id == ID_BOS || id == ID_EOS || id == ID_SP || id == ID_PAU || id == ID_Q || id == ID_EX; }
    static bool is_major_break(int id) { return id == ID_PAU || id == ID_EOS || id == ID_Q || id == ID_EX; }
    static bool is_voiceless_c(int id)
    {
        return id == ID_K || id == ID_S || id == ID_T || id == ID_H || id == ID_P || id == ID_F ||
               id == ID_SH || id == ID_CH || id == ID_TS || id == ID_KY || id == ID_HY || id == ID_PY || id == ID_FY || id == ID_TY || id == ID_KW;
    }
    static bool is_fric(int id) { return id == ID_S || id == ID_SH || id == ID_H || id == ID_F || id == ID_HY || id == ID_FY; }
    static bool is_mora_end(int id) { return (id >= ID_A && id <= ID_UO) || id == ID_N || id == ID_CL; }
    static bool is_aspirated_fric(int id)
    {
        return is_vless_v(id) || id == ID_S || id == ID_SH || id == ID_H || id == ID_F || id == ID_CH || id == ID_TS ||
               id == ID_T || id == ID_K || id == ID_P || id == ID_HY || id == ID_KY || id == ID_PY || id == ID_TY;
    }

    private struct Mora
    {
        public int first, second, n;
        public readonly int this[int i] => i == 0 ? first : second;
    }

    private static readonly sbyte[] C1 = {
        ID_A,ID_A,ID_I,ID_I,ID_U,ID_U,ID_E,ID_E,ID_O,ID_O, // ァアィイゥウェエォオ
        ID_K,ID_G,ID_K,ID_G,ID_K,ID_G,ID_K,ID_G,ID_K,ID_G, // カガキギクグケゲコゴ
        ID_S,ID_Z,ID_SH,ID_J,ID_S,ID_Z,ID_S,ID_Z,ID_S,ID_Z,// サザシジスズセゼソゾ
        ID_T,ID_D,ID_CH,ID_J,ID_CL,ID_TS,ID_Z,ID_T,ID_D,ID_T,ID_D, // タダチヂッツヅテデトド
        ID_N0,ID_N0,ID_N0,ID_N0,ID_N0,                     // ナニヌネノ
        ID_H,ID_B,ID_P,ID_H,ID_B,ID_P,ID_F,ID_B,ID_P,ID_H,ID_B,ID_P,ID_H,ID_B,ID_P, // ハバパ..ホボポ
        ID_M,ID_M,ID_M,ID_M,ID_M,                          // マミムメモ
        ID_Y,ID_Y,ID_Y,ID_Y,ID_Y,ID_Y,                     // ャヤュユョヨ
        ID_R,ID_R,ID_R,ID_R,ID_R,                          // ラリルレロ
        ID_W,ID_W,ID_I,ID_E,ID_O,ID_N,ID_V,                // ヮワヰヱヲンヴ
        ID_K,ID_K,ID_V,ID_V,ID_V,ID_V                      // ヵヶヷヸヹヺ
    };

    private static readonly sbyte[] C2 = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        ID_A,ID_A,ID_I,ID_I,ID_U,ID_U,ID_E,ID_E,ID_O,ID_O,
        ID_A,ID_A,ID_I,ID_I,ID_U,ID_U,ID_E,ID_E,ID_O,ID_O,
        ID_A,ID_A,ID_I,ID_I,-1,ID_U,ID_U,ID_E,ID_E,ID_O,ID_O,
        ID_A,ID_I,ID_U,ID_E,ID_O,
        ID_A,ID_A,ID_A,ID_I,ID_I,ID_I,ID_U,ID_U,ID_U,ID_E,ID_E,ID_E,ID_O,ID_O,ID_O,
        ID_A,ID_I,ID_U,ID_E,ID_O,
        ID_A,ID_A,ID_U,ID_U,ID_O,ID_O,
        ID_A,ID_I,ID_U,ID_E,ID_O,
        ID_A,ID_A,-1,-1,-1,-1,ID_U,
        ID_A,ID_E,ID_A,ID_I,ID_E,ID_O
    };

    static bool TryGetMonograph(int c, ref Mora m)
    {
        // Table for U+30A1 (ァ) .. U+30FA (ヺ): 90 entries
        if (c < 0x30A1 || c > 0x30FA) return false;
        int idx = (int)(c - 0x30A1);
        m.first = C1[idx];
        if (C2[idx] >= 0) { m.second = C2[idx]; m.n = 2; } else { m.n = 1; }
        return true;
    }

    static bool TryGetDigraph(int h, int s, ref Mora m)
    {
        // Small kana: ァ(A1) ィ(A3) ゥ(A5) ェ(A7) ォ(A9) ャ(E3) ュ(E5) ョ(E7) ヮ(EE)
        int sv = -1;
        if (s == 0x30E3) sv = ID_A;
        else if (s == 0x30E5) sv = ID_U;
        else if (s == 0x30E7) sv = ID_O; else if (s == 0x30A7) sv = ID_E;
        if (sv >= 0)
        {
            int th = -1;
            switch (h)
            {
                case 0x30AD: th = ID_KY; break; // キ
                case 0x30AE: th = ID_GY; break; // ギ
                case 0x30B7: th = ID_SH; break; // シ
                case 0x30B8: th = ID_J; break; // ジ
                case 0x30C1: th = ID_CH; break; // チ
                case 0x30C2: th = ID_J; break; // ヂ
                case 0x30CB: th = ID_NY; break; // ニ
                case 0x30D2: th = ID_HY; break; // ヒ
                case 0x30D3: th = ID_BY; break; // ビ
                case 0x30D4: th = ID_PY; break; // ピ
                case 0x30DF: th = ID_MY; break; // ミ
                case 0x30EA: th = ID_RY; break; // リ
            }
            if (th >= 0) { m.first = th; m.second = sv; m.n = 2; return true; }
        }
        int v5 = -1;
        if (s == 0x30A1) v5 = ID_A;
        else if (s == 0x30A3) v5 = ID_I;
        else if (s == 0x30A5) v5 = ID_U;
        else if (s == 0x30A7) v5 = ID_E; else if (s == 0x30A9) v5 = ID_O;
        if (h == 0x30D5)
        { // フ
            if (v5 >= 0 && v5 != ID_U) { m.first = ID_F; m.second = v5; m.n = 2; return true; }
            if (s == 0x30E3 || s == 0x30E5 || s == 0x30E7) { m.first = ID_FY; m.second = (s == 0x30E3 ? ID_A : (s == 0x30E5 ? ID_U : ID_O)); m.n = 2; return true; }
        }
        else if (h == 0x30C6 || h == 0x30C7)
        { // テ デ
            int c0 = (h == 0x30C6) ? ID_T : ID_D, cy = (h == 0x30C6) ? ID_TY : ID_DY;
            if (s == 0x30A3) { m.first = c0; m.second = ID_I; m.n = 2; return true; }
            if (s == 0x30E3 || s == 0x30E5 || s == 0x30E7) { m.first = cy; m.second = (s == 0x30E3 ? ID_A : (s == 0x30E5 ? ID_U : ID_O)); m.n = 2; return true; }
        }
        else if (h == 0x30C8 && s == 0x30A5) { m.first = ID_T; m.second = ID_U; m.n = 2; return true; }
        else if (h == 0x30C9 && s == 0x30A5) { m.first = ID_D; m.second = ID_U; m.n = 2; return true; }
        else if (h == 0x30A6 && (s == 0x30A3 || s == 0x30A7 || s == 0x30A9)) { m.first = ID_W; m.second = v5; m.n = 2; return true; }
        else if (h == 0x30F4 && v5 >= 0 && v5 != ID_U) { m.first = ID_V; m.second = v5; m.n = 2; return true; }
        else if (h == 0x30C4 && v5 >= 0 && v5 != ID_U) { m.first = ID_TS; m.second = v5; m.n = 2; return true; }
        else if (h == 0x30B9 && s == 0x30A3) { m.first = ID_S; m.second = ID_I; m.n = 2; return true; }
        else if (h == 0x30BA && s == 0x30A3) { m.first = ID_Z; m.second = ID_I; m.n = 2; return true; }
        else if (h == 0x30A4 && s == 0x30A7) { m.first = ID_Y; m.second = ID_E; m.n = 2; return true; }
        else if ((h == 0x30AF || h == 0x30B0) && (v5 >= 0 || s == 0x30EE))
        {
            m.first = (h == 0x30AF) ? ID_KW : ID_GW;
            m.second = (s == 0x30EE) ? ID_A : v5;
            m.n = 2; return true;
        }
        return false;
    }

    static bool is_small_kana(int c)
    {
        return c == 0x30A1 || c == 0x30A3 || c == 0x30A5 || c == 0x30A7 || c == 0x30A9 || c == 0x30E3 || c == 0x30E5 || c == 0x30E7 || c == 0x30EE;
    }

    static void GetMoras(List<int> s, int len, List<Mora> moraList)
    {
        int i = 0;
        while (i < len)
        {
            Mora m = default;
            if (i + 1 < len && is_small_kana(s[i + 1]) && TryGetDigraph(s[i], s[i + 1], ref m))
            {
                moraList.Add(m); i += 2; continue;
            }
            if (s[i] == 0x30FC)
            { // ー
                if (moraList.Count > 0 && moraList[moraList.Count - 1].n == 1 && moraList[moraList.Count - 1][0] == ID_N)
                {
                    m.first = ID_N; m.n = 1; moraList.Add(m);
                }
                else
                {
                    int last_v = -1;
                    for (int k = moraList.Count - 1; k >= 0 && last_v < 0; k--)
                        for (int j = moraList[k].n - 1; j >= 0; j--)
                            if (is_vowel_id(moraList[k][j])) { last_v = moraList[k][j]; break; }
                    if (last_v >= 0) { m.first = last_v; m.n = 1; moraList.Add(m); }
                }
            }
            else if (TryGetMonograph(s[i], ref m))
            {
                moraList.Add(m);
            }
            i++;
        }
    }

    // Convert Hiragana/Katakana + optional accent (', /, _) & punctuation -> exact (ids, pit) with Japanese devoicing!
    static bool TryGetPhonemes(string input, List<int> ids, List<int> pit)
    {
        var raw = new List<int>();
        foreach (var rune in input.EnumerateRunes()) raw.Add(rune.Value);

        // Detect trailing punctuation (?, !, 。)
        int fin = 0;
        for (int i = raw.Count - 1; i >= 0; i--)
        {
            int c = raw[i];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0x3000) continue;
            if (c == '?' || c == 0xFF1F) { fin = ID_Q; break; }
            if (c == '!' || c == 0xFF01) { fin = ID_EX; break; }
            if (c == 0x3002 || c == '.') { fin = ID_PAU; break; }
            break;
        }

        // Normalize Hiragana -> Katakana and punctuation -> separators ('_' for 、。！？, '/' for / or space)
        var phrases = new List<(List<int> s, int sep)>();
        var cur = new List<int>();
        void push_phrase(int sep)
        {
            if (cur.Count != 0)
            {
                phrases.Add((cur, sep));
                cur = new List<int>();
            }
            else if (phrases.Count != 0 && sep == 2)
            {
                phrases[^1] = (phrases[^1].s, 2);
            }
        }
        for (int i = 0; i < raw.Count; i++)
        {
            int c = raw[i];
            if (c >= 0x3041 && c <= 0x3096) c += 0x60; // Hiragana -> Katakana!
            if (c == '/' || c == ' ' || c == 0x3000) { push_phrase(1); }
            else if (c == '_' || c == 0x3001 || c == ',' || c == 0x3002 || c == '.' || c == '?' || c == 0xFF1F || c == '!' || c == 0xFF01)
            {
                push_phrase(2);
            }
            else if (c == '\'' || (c >= 0x30A1 && c <= 0x30FA) || c == 0x30FC)
            {
                cur.Add(c);
            }
        }
        push_phrase(0);

        var moras = new List<Mora>();
        var high = new List<int>(); var brk = new List<int>(); var falls_end = new List<int>();
        for (int pi = 0; pi < phrases.Count; pi++)
        {
            var ph = phrases[pi];
            var plain = new List<int>(); var pre = new List<int>();
            int at = -1;
            for (int i = 0; i < ph.s.Count; i++)
            {
                if (ph.s[i] == '\'') { if (at < 0) at = i; }
                else { plain.Add(ph.s[i]); if (at < 0) pre.Add(ph.s[i]); }
            }
            if (plain.Count == 0) continue;
            var pm = new List<Mora>();
            GetMoras(plain, plain.Count, pm);
            if (pm.Count == 0) continue;
            int n = pm.Count, nucleus = n;
            if (at > 0)
            {
                var pre_m = new List<Mora>();
                GetMoras(pre, pre.Count, pre_m);
                nucleus = pre_m.Count;
            }
            if (nucleus >= n) nucleus = 0;
            for (int j = 0; j < n; j++)
            {
                int h = (nucleus == 1) ? (j == 0 ? 1 : 0) : ((j > 0 && (nucleus == 0 || j < nucleus)) ? 1 : 0);
                high.Add(h); brk.Add(0); falls_end.Add(0); moras.Add(pm[j]);
            }
            if (ph.s.Count > 0 && ph.s[ph.s.Count - 1] == '\'') falls_end[falls_end.Count - 1] = 1;
            if (ph.sep != 0) brk[brk.Count - 1] = ph.sep;
        }

        if (moras.Count == 0) return false;
        brk[brk.Count - 1] = 0;

        ids.Add(ID_BOS); pit.Add(0);
        for (int j = 0; j < moras.Count; j++)
        {
            bool last_of_phrase = (brk[j] != 0) || (j + 1 == moras.Count);
            int val = 0 == high[j] ? 1 : ((!last_of_phrase && high[j + 1] == 0) ? 3 : 2);
            if (falls_end[j] != 0) val = 3;
            for (int k = 0; k < moras[j].n; k++) { ids.Add(moras[j][k]); pit.Add(val); }
            if (brk[j] == 1) { ids.Add(ID_SP); pit.Add(0); }
            else if (brk[j] == 2) { ids.Add(ID_PAU); pit.Add(0); }
        }
        if (fin != 0) { ids.Add(fin); pit.Add(0); }
        ids.Add(ID_EOS); pit.Add(0);

        // Exact Japanese vowel devoicing (frontend.py::devoice)
        var dm = new List<DMora>();
        int o0 = -1, ol = -1;
        for (int i = 0; i < ids.Count; i++)
        {
            int s = ids[i];
            if (s == ID_SP || s == ID_PAU || s == ID_Q || s == ID_EX || s == ID_EOS)
            {
                if (dm.Count > 0 && (dm[dm.Count - 1].after == 0 || dm[dm.Count - 1].after == ID_SP)) dm[^1] = dm[^1] with { after = s };
            }
            else if (is_mora_end(s))
            {
                dm.Add(new(o0, ol, i, pit[i], 0));
                o0 = ol = -1;
            }
            else if (!is_break_id(s) && s != ID_PAD && s != ID_UNK)
            {
                if (o0 < 0) o0 = s;
                ol = s;
            }
        }
        static bool is_last(int a) => a == ID_PAU || a == ID_Q || a == ID_EX || a == ID_EOS;
        bool cand(DMora m)
        {
            int v = ids[m.end_idx];
            return (v == ID_I || v == ID_U) && m.onset_last >= 0 && is_voiceless_c(m.onset_last);
        }
        bool can_dv(int k)
        {
            DMora m = dm[k];
            if (k + 1 < dm.Count && !is_last(m.after))
            {
                DMora nxt = dm[k + 1];
                return m.p != 3 && ids[nxt.end_idx] != ID_CL && nxt.onset0 >= 0 && is_voiceless_c(nxt.onset0);
            }
            return m.onset_last == ID_S && ids[m.end_idx] == ID_U;
        }
        var done = new bool[dm.Count];
        for (int k = 0; k < dm.Count;)
        {
            if (!cand(dm[k]) || (k > 0 && done[k - 1]) || !can_dv(k)) { k++; continue; }
            if (k + 1 < dm.Count && !is_last(dm[k].after) && dm[k + 1].onset0 >= 0 && is_fric(dm[k + 1].onset0) && cand(dm[k + 1]) && can_dv(k + 1))
            {
                done[k + 1] = true; k += 2; continue;
            }
            done[k] = true; k++;
        }
        for (int k = 0; k < dm.Count; k++)
        {
            if (done[k])
            {
                int index = dm[k].end_idx;
                int v = ids[index];
                if (v == ID_I) ids[index] = ID_UI;
                else if (v == ID_U) ids[index] = ID_UU;
            }
        }
        return true;
    }

    private readonly record struct DMora(int onset0, int onset_last, int end_idx, int p, int after);
}
