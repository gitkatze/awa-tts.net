// Ported from awa-tts (Copyright 2026 awa-tts contributors).
// SPDX-License-Identifier: Apache-2.0
namespace AwaTts;

public sealed partial class JapaneseReadingModel
{
    private static readonly char[] KEYS = { 'k', 'g', 's', 'z', 't', 'd', 'n', 'h', 'b', 'p', 'm', 'r' };

    private static readonly ushort[] SM_Y = { 0x30E3, 0, 0x30E5, 0x30A7, 0x30E7 }; // ャ, -, ュ, ェ, ョ

    private static readonly string[] ALPHA_SPELL = {
        "エー","ビー","シー","ディー","イー","エフ","ジー","エイチ","アイ","ジェー","ケー","エル","エム",
        "エヌ","オー","ピー","キュー","アール","エス","ティー","ユー","ブイ","ダブリュー","エックス","ワイ","ゼット"
    };

    private static readonly ushort[] VOWEL_K = { 0x30A2, 0x30A4, 0x30A6, 0x30A8, 0x30AA };

    private static readonly ushort[] CODA_K = {
        0x30A2,0x30D6,0x30AF,0x30C9,0x30A8,0x30D5,0x30B0,0,0x30A4,0x30B8,0x30AF,0x30EB,0x30E0,
        0x30F3,0x30AA,0x30D7,0x30AF,0x30EB,0x30B9,0x30C8,0x30A6,0x30D6,0x30A6,0,0x30A4,0x30BA
    };

    private static readonly string[] DIG_K = { "ゼロ", "イチ", "ニ", "サン", "ヨン", "ゴ", "ロク", "ナナ", "ハチ", "キュー" };

    static bool is_kanji(int c) { return (c >= 0x4E00 && c <= 0x9FFF) || c == 0x3005; }
    static bool is_hira(int c) { return c >= 0x3041 && c <= 0x3096; }
    static bool is_kata(int c) { return (c >= 0x30A1 && c <= 0x30FA) || c == 0x30FC; }
    static bool is_alpha_u(int c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
    static char to_lower_c(int c) { return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : (char)c; }
    static bool is_vowel_c(char c) { return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y'; }
    static int vowel_idx(char c)
    {
        if (c == 'a') return 0; if (c == 'i') return 1; if (c == 'u') return 2; if (c == 'e') return 3; if (c == 'o') return 4;
        return -1;
    }

    // c: 'k','g','s','z','t','d','n','h','b','p','m','r','y','w','f','v','j','c','l','x'
    static bool TryAppendSyllable(char c, int v, List<int> output)
    {
        if (v < 0 || v > 4) return false;
        ushort[,] ROWS = {
            {0x30AB,0x30AD,0x30AF,0x30B1,0x30B3}, // 0: k カキクケコ
            {0x30AC,0x30AE,0x30B0,0x30B2,0x30B4}, // 1: g ガギグゲゴ
            {0x30B5,0x30B7,0x30B9,0x30BB,0x30BD}, // 2: s サシスセソ
            {0x30B6,0x30B8,0x30BA,0x30BC,0x30BE}, // 3: z ザジズゼゾ
            {0x30BF,0x30C1,0x30C4,0x30C6,0x30C8}, // 4: t タチツテト
            {0x30C0,0x30C2,0x30C5,0x30C7,0x30C9}, // 5: d ダヂヅデド
            {0x30CA,0x30CB,0x30CC,0x30CD,0x30CE}, // 6: n ナニヌネノ
            {0x30CF,0x30D2,0x30D5,0x30D8,0x30DB}, // 7: h ハヒフヘホ
            {0x30D0,0x30D3,0x30D6,0x30D9,0x30DC}, // 8: b バビブベボ
            {0x30D1,0x30D4,0x30D7,0x30DA,0x30DD}, // 9: p パピプペポ
            {0x30DE,0x30DF,0x30E0,0x30E1,0x30E2}, // 10: m マミムメモ
            {0x30E9,0x30EA,0x30EB,0x30EC,0x30ED}, // 11: r/l ラリルレロ
        };
        ushort[] SM_V = { 0x30A1, 0x30A3, 0x30A5, 0x30A7, 0x30A9 }; // ァィゥェォ
        if (c == 'c') c = (v == 1 || v == 3) ? 's' : 'k';
        if (c == 'l') c = 'r';
        if (c == 't' && v == 1) { output.Add(0x30C6); output.Add(0x30A3); return true; } // ti -> ティ
        if (c == 't' && v == 2) { output.Add(0x30C8); output.Add(0x30A5); return true; } // tu -> トゥ
        if (c == 'd' && v == 1) { output.Add(0x30C7); output.Add(0x30A3); return true; } // di -> ディ
        if (c == 'd' && v == 2) { output.Add(0x30C9); output.Add(0x30A5); return true; } // du -> ドゥ
        if (c == 'y')
        {
            ushort[] YV = { 0x30E4, 0x30A4, 0x30E6, 0x30A4, 0x30E8 };
            output.Add(YV[v]); if (v == 3) output.Add(0x30A7); return true;
        }
        if (c == 'w')
        {
            if (v == 0) output.Add(0x30EF);
            else if (v == 2) output.Add(0x30A6);
            else { output.Add(0x30A6); output.Add(SM_V[v]); }
            return true;
        }
        if (c == 'f') { output.Add(0x30D5); if (v != 2) output.Add(SM_V[v]); return true; }
        if (c == 'v') { output.Add(0x30F4); if (v != 2) output.Add(SM_V[v]); return true; }
        if (c == 'j')
        {
            output.Add(0x30B8);
            if (v == 0) output.Add(0x30E3); else if (v == 2) output.Add(0x30E5); else if (v == 3) output.Add(0x30A7); else if (v == 4) output.Add(0x30E7);
            return true;
        }
        if (c == 'x') { output.Add(0x30AF); return TryAppendSyllable('s', v, output); }
        for (int r = 0; r < 12; r++) if (KEYS[r] == c) { output.Add(ROWS[r, v]); return true; }
        return false;
    }

    static bool TryAppendYoon(char c, int v, List<int> output)
    {
        if (v == 1 || v < 0 || v > 4) return false;
        if (c == 'j') return TryAppendSyllable('j', v, output);
        if (c == 'c') c = 't';
        if (c == 'l') c = 'r';
        if (c == 'f' || c == 'v') { output.Add(c == 'f' ? 0x30D5 : 0x30F4); output.Add(SM_Y[v]); return true; }
        if (c == 't') { output.Add(0x30C1); output.Add(SM_Y[v]); return true; }
        if (c == 'd') { output.Add(0x30C2); output.Add(SM_Y[v]); return true; }
        if (!TryAppendSyllable(c, 1, output)) return false;
        output.Add(SM_Y[v]);
        return true;
    }

    // Compact 0-byte-model English/Romaji/Acronym -> Katakana converter
    static void AppendAsciiSubword(ReadOnlySpan<char> orig, int n, List<int> output)
    {
        if (n <= 0) return;
        bool has_v = false, all_up = true;
        for (int i = 0; i < n; i++)
        {
            char lc = to_lower_c(orig[i]);
            if (is_vowel_c(lc)) has_v = true;
            if (!(orig[i] >= 'A' && orig[i] <= 'Z')) all_up = false;
        }
        if (n == 1 || !has_v || (all_up && n <= 3))
        {
            for (int i = 0; i < n; i++)
            {
                int idx = to_lower_c(orig[i]) - 'a';
                if (idx >= 0 && idx < 26) AppendCodePoints(ALPHA_SPELL[idx], output);
            }
            return;
        }

        Span<char> w = stackalloc char[128];
        int wn = n < 127 ? n : 127;
        for (int i = 0; i < wn; i++) w[i] = to_lower_c(orig[i]);
        w[wn] = '\0';


        for (int i = 0; i < wn;)
        {
            int rem = wn - i;
            char c0 = w[i], c1 = rem > 1 ? w[i + 1] : '\0', c2 = rem > 2 ? w[i + 2] : '\0';
            // 4-char: tion/sion -> ション, ltsu/xtsu -> ッ
            if (rem >= 4 && (c0 == 't' || c0 == 's') && w.Slice(i + 1, 3).SequenceEqual("ion")) { AppendCodePoints("ション", output); i += 4; continue; }
            if (rem >= 4 && (c0 == 'l' || c0 == 'x') && w.Slice(i + 1, 3).SequenceEqual("tsu")) { output.Add(0x30C3); i += 4; continue; }
            // tch -> ッ + ch
            if (rem >= 3 && c0 == 't' && c1 == 'c' && c2 == 'h') { output.Add(0x30C3); i++; continue; }
            // ght -> ト
            if (rem >= 3 && c0 == 'g' && c1 == 'h' && c2 == 't') { output.Add(0x30C8); i += 3; continue; }
            if (rem >= 3 && (c0 == 'l' || c0 == 'x') && c1 == 't' && c2 == 'u') { output.Add(0x30C3); i += 3; continue; }
            // Double consonants
            if (rem >= 2 && c0 == c1 && !is_vowel_c(c0))
            {
                if (c0 == 'n') { output.Add(0x30F3); i++; continue; }
                if (c0 == 'l' || c0 == 'm' || c0 == 'r' || c0 == 'f') { i++; continue; }
                if (rem >= 3 && (is_vowel_c(c2) || c2 == 'h' || c2 == 'y' || c2 == 'r')) output.Add(0x30C3);
                i++; continue;
            }
            // Digraph + vowel: sh/ch/ts/th/ph/wh/qu
            if (rem >= 2)
            {
                int v2 = vowel_idx(c2);
                if (c0 == 's' && c1 == 'h')
                {
                    if (v2 >= 0) { if (v2 == 1) output.Add(0x30B7); else TryAppendYoon('s', v2, output); i += 3; continue; }
                    AppendCodePoints("シュ", output); i += 2; continue;
                }
                if (c0 == 'c' && c1 == 'h')
                {
                    if (v2 >= 0) { if (v2 == 1) output.Add(0x30C1); else TryAppendYoon('t', v2, output); i += 3; continue; }
                    output.Add(0x30C1); i += 2; continue;
                }
                if (c0 == 't' && c1 == 's' && v2 >= 0)
                {
                    ushort[] SM_V = { 0x30A1, 0x30A3, 0, 0x30A7, 0x30A9 };
                    output.Add(0x30C4); if (SM_V[v2] != 0) output.Add(SM_V[v2]); i += 3; continue;
                }
                if (c0 == 't' && c1 == 'h')
                {
                    if (v2 >= 0) { TryAppendSyllable(v2 == 3 && rem == 3 ? 'z' : 's', v2 == 3 && rem == 3 ? 0 : v2, output); i += 3; continue; }
                    output.Add(0x30B9); i += 2; continue;
                }
                if (c0 == 'p' && c1 == 'h')
                {
                    if (v2 >= 0) { TryAppendSyllable('f', v2, output); i += 3; continue; }
                    output.Add(0x30D5); i += 2; continue;
                }
                if (c0 == 'w' && c1 == 'h' && v2 >= 0)
                {
                    if (v2 == 4) output.Add(0x30DB); else TryAppendSyllable('w', v2, output);
                    i += 3; continue;
                }
                if (c0 == 'q' && c1 == 'u')
                {
                    output.Add(0x30AF);
                    if (v2 >= 0 && v2 != 2) TryAppendSyllable('w', v2, output);
                    i += (v2 >= 0 ? 3 : 2); continue;
                }
                // Yōon: C + y + V
                if (c1 == 'y' && v2 >= 0 && TryAppendYoon(c0, v2, output)) { i += 3; continue; }
                // Consonant + y (as vowel 'i', e.g. python -> ピソン, tiny -> ティニ, happy -> ハッピ)
                if (c1 == 'y' && v2 < 0 && TryAppendSyllable(c0, 1, output)) { i += 2; continue; }
                // English digraphs: ck, ng, ee, oo
                if (c0 == 'c' && c1 == 'k') { output.Add(0x30AF); i += 2; continue; }
                if (c0 == 'n' && c1 == 'g' && v2 < 0) { output.Add(0x30F3); output.Add(0x30B0); i += 2; continue; }
                if (c0 == 'e' && c1 == 'e') { output.Add(0x30A4); output.Add(0x30FC); i += 2; continue; }
                if (c0 == 'o' && c1 == 'o') { output.Add(0x30A6); output.Add(0x30FC); i += 2; continue; }
                // Standard CV syllable
                int v1 = vowel_idx(c1);
                if (v1 >= 0 && TryAppendSyllable(c0, v1, output)) { i += 2; continue; }
            }
            // Single vowel or coda consonant
            int v0 = vowel_idx(c0);
            if (v0 >= 0) { output.Add(VOWEL_K[v0]); i++; continue; }
            if (c0 == 'r' && i > 0 && is_vowel_c(w[i - 1]) && (i + 1 >= wn || !is_vowel_c(w[i + 1])))
            {
                output.Add(0x30FC); i++; continue;
            }
            if (c0 == 'x') { output.Add(0x30AF); output.Add(0x30B9); i++; continue; }
            int idx = c0 - 'a';
            if (idx >= 0 && idx < 26 && CODA_K[idx] != 0) output.Add(CODA_K[idx]);
            i++;
        }
    }

    // Compact Japanese Arabic numerals -> Katakana + English/Romaji -> Katakana + 々 expansion
    static void NormalizeText(string text, List<int> output)
    {
        var raw = new List<int>();
        foreach (var rune in text.EnumerateRunes()) raw.Add(rune.Value);
        for (int i = 0; i < raw.Count; i++)
        {
            int c = raw[i];
            if (c >= 0xFF10 && c <= 0xFF19) raw[i] = '0' + (c - 0xFF10);
            else if (c >= 0xFF21 && c <= 0xFF3A) raw[i] = 'A' + (c - 0xFF21);
            else if (c >= 0xFF41 && c <= 0xFF5A) raw[i] = 'a' + (c - 0xFF41);
        }
        void push_four(int v)
        {
            int[] U = { 1000, 100, 10, 1 };
            string[] UK = { "セン", "ヒャク", "ジュー", "" };
            for (int i = 0; i < 4; i++)
            {
                int q = v / U[i]; v %= U[i];
                if (q != 0) { if (!(q == 1 && UK[i].Length != 0)) AppendCodePoints(DIG_K[q], output); if (UK[i].Length != 0) AppendCodePoints(UK[i], output); }
            }
        }
        Span<char> buf = stackalloc char[128];
        for (int i = 0; i < raw.Count;)
        {
            int c = raw[i];
            if (c >= '0' && c <= '9')
            {
                ulong val = 0; int len = 0; bool lead0 = (c == '0');
                int j = i;
                while (j < raw.Count)
                {
                    int x = raw[j];
                    if (x >= '0' && x <= '9') { if (len < 12) val = val * 10 + (uint)(x - '0'); len++; j++; }
                    else if (x == ',' && j + 1 < raw.Count && raw[j + 1] >= '0' && raw[j + 1] <= '9') j++;
                    else break;
                }
                if (len > 12 || (len > 1 && lead0))
                {
                    for (int k = i; k < j; k++) if (raw[k] >= '0' && raw[k] <= '9') AppendCodePoints(DIG_K[raw[k] - '0'], output);
                }
                else if (val == 0) { AppendCodePoints(DIG_K[0], output); }
                else
                {
                    ulong oku = val / 100000000UL; val %= 100000000UL;
                    ulong man = val / 10000UL; val %= 10000UL;
                    if (oku != 0) { push_four((int)oku); AppendCodePoints("オク", output); }
                    if (man != 0) { push_four((int)man); AppendCodePoints("マン", output); }
                    if (val != 0) push_four((int)val);
                }
                if (j + 1 < raw.Count && raw[j] == '.' && raw[j + 1] >= '0' && raw[j + 1] <= '9')
                {
                    AppendCodePoints("テン", output);
                    j++;
                    while (j < raw.Count && raw[j] >= '0' && raw[j] <= '9') { AppendCodePoints(DIG_K[raw[j] - '0'], output); j++; }
                }
                i = j; continue;
            }
            if (is_alpha_u(c))
            {
                int j = i;
                while (j < raw.Count && is_alpha_u(raw[j])) j++;
                int s = i;
                while (s < j)
                {
                    int e = s + 1;
                    while (e < j)
                    {
                        bool prev_lo = (raw[e - 1] >= 'a' && raw[e - 1] <= 'z');
                        bool cur_up = (raw[e] >= 'A' && raw[e] <= 'Z');
                        bool nxt_lo = (e + 1 < j && raw[e + 1] >= 'a' && raw[e + 1] <= 'z');
                        if (prev_lo && cur_up) break;
                        if (cur_up && nxt_lo && e - s >= 2) break;
                        e++;
                    }

                    int n = (e - s < 127) ? (e - s) : 127;
                    for (int k = 0; k < n; k++) buf[k] = (char)raw[s + k];
                    AppendAsciiSubword(buf, n, output);
                    s = e;
                }
                if (j + 1 < raw.Count && (raw[j] == ' ' || raw[j] == '-') && is_alpha_u(raw[j + 1]))
                {
                    output.Add('/');
                    j++;
                }
                i = j; continue;
            }
            if (c == 0x3005 && output.Count > 0 && is_kanji(output[output.Count - 1])) output.Add(output[output.Count - 1]);
            else output.Add(c);
            i++;
        }
    }
    private static void AppendCodePoints(string text, List<int> output)
    {
        foreach (var rune in text.EnumerateRunes())
            output.Add(rune.Value);
    }
}
