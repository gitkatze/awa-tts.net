// Ported from awa-tts (Copyright 2026 awa-tts contributors).
// SPDX-License-Identifier: Apache-2.0
using System.Text;

namespace AwaTts;

public sealed partial class JapaneseReadingModel
{
    private readonly record struct Tok(uint ch, int off, int len, bool pause);

    private static readonly (string k, string r)[] JUKUS = [
        ("二十歳","ハタチ"),("二十日","ハツカ"),("可愛い","カワイー"),("面白い","オモシロイ"),("大丈夫","ダイジョーブ"),
        ("今日","キョー"),("明日","アシタ"),("昨日","キノー"),("今年","コトシ"),("日本","ニホン"),
        ("大人","オトナ"),("一人","ヒトリ"),("二人","フタリ"),("友達","トモダチ"),("時計","トケー"),
        ("眼鏡","メガネ"),("上手","ジョーズ"),("下手","ヘタ"),("今朝","ケサ"),("田舎","イナカ"),
        ("土産","ミヤゲ"),("部屋","ヘヤ"),("笑顔","エガオ"),("紅葉","モミジ"),("梅雨","ツユ"),
        ("相撲","スモー"),("浴衣","ユカタ"),("素敵","ステキ"),("綺麗","キレー"),
        ("以下","イカ"),("以上","イジョー"),("以外","イガイ"),("以内","イナイ"),
        ("音声","オンセー"),("合成","ゴーセー"),("場合","バアイ"),("大声","オーゴエ"),
        ("二日","フツカ"),("三日","ミッカ"),("四日","ヨッカ"),("五日","イツカ"),("六日","ムイカ"),
        ("七日","ナノカ"),("八日","ヨーカ"),("九日","ココノカ"),("十日","トーカ"),
     ];

    public string GetReading(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        var output = new StringBuilder();
        var s = new List<int>(); NormalizeText(text, s);

        Span<uint> hs = stackalloc uint[3];
        var toks = new List<Tok>(); var tbuf = new List<uint>();
        for (int i = 0; i < s.Count;)
        {
            bool hit = false;
            foreach (var jk in JUKUS)
            {
                var kc = jk.k;
                if (i + kc.Length <= s.Count)
                {
                    bool eq = true;
                    for (int j = 0; j < kc.Length; j++) if (s[i + j] != kc[j]) { eq = false; break; }
                    if (eq)
                    {
                        var rc = jk.r;
                        int off = tbuf.Count; for (int j = 0; j < rc.Length; j++) tbuf.Add((uint)rc[j]);
                        toks.Add(new((uint)s[i], off, rc.Length, false));
                        i += kc.Length; hit = true; break;
                    }
                }
            }
            if (hit) continue;
            uint ch = (uint)s[i];
            if (ch == '/')
            {
                toks.Add(new(ch, 0, 0, false)); i++; continue;
            }
            if (ch == 0x3001 || ch == ',' || ch == 0x3002 || ch == '.' || ch == 0xFF01 || ch == '!' || ch == 0xFF1F || ch == '?')
            {
                toks.Add(new(ch, 0, 0, true)); i++; continue;
            }
            if (is_hira((int)ch))
            {
                uint k = ch + 0x60;
                if (ch == 0x306F)
                {
                    uint pr = i > 0 ? (uint)s[i - 1] : 0, nx = i + 1 < s.Count ? (uint)s[i + 1] : 0;
                    bool p_part = is_kanji((int)pr) || is_kata((int)pr) || pr == 0x3057 || pr == 0x308C || pr == 0x306E || pr == 0x3053 || pr == 0x305D || pr == 0x3042 ||
                                  pr == 0x306B || pr == 0x3067 || pr == 0x3066 || pr == 0x3068 || pr == 0x3082 || pr == 0x3093 || pr == 0x304B || pr == 0x306A;
                    bool n_part = nx == 0x3001 || nx == 0x3002 || nx == ' ' || is_kanji((int)nx);
                    if (i > 0 && (p_part || n_part) && !((pr == 0x304A || pr == 0x3053) && nx == 0x3088)) k = 0x30EF;
                }
                else if (ch == 0x3078 && i > 0 && (is_kanji((int)s[i - 1]) || is_kata((int)s[i - 1]) || s[i - 1] == 0x306E || s[i - 1] == 0x3068))
                {
                    k = 0x30A8;
                }
                else if (ch == 0x3092) k = 0x30AA;
                int off = tbuf.Count; tbuf.Add(k);
                toks.Add(new(ch, off, 1, false));
            }
            else if (is_kata((int)ch))
            {
                int off = tbuf.Count; tbuf.Add(ch);
                toks.Add(new(ch, off, 1, false));
            }
            else if (is_kanji((int)ch))
            {
                int ki = Array.BinarySearch(cps, ch);
                if (ki >= 0)
                {
                    int nc = k_nc[ki], chosen = 0;
                    if (nc > 1)
                    {
                        bool adj_k = (i > 0 && is_kanji((int)s[i - 1])) || (i + 1 < s.Count && is_kanji((int)s[i + 1]));
                        int def_ci = adj_k ? 0 : 1;
                        chosen = def_ci;
                        uint cp_p = i > 0 ? (uint)s[i - 1] : 0, cp_n = i + 1 < s.Count ? (uint)s[i + 1] : 0;
                        hs[0] = GetContextKey(3, cp_p, ch, cp_n);
                        hs[1] = GetContextKey(2, 0, ch, cp_n);
                        hs[2] = GetContextKey(1, cp_p, ch, 0);
                        if (nc == 2)
                        {
                            for (int t = 0; t < 3; t++)
                            {
                                if (Array.BinarySearch(ov2_keys, hs[t]) >= 0) { chosen = 1 - def_ci; break; }
                            }
                        }
                        else
                        {
                            for (int t = 0; t < 3; t++)
                            {
                                int pos = Array.BinarySearch(ov3_keys, hs[t]);
                                if (pos >= 0 && ov3_vals[pos] < nc) { chosen = ov3_vals[pos]; break; }
                            }
                        }
                    }
                    int rid = k_rids[k_off[ki] + chosen];
                    int off = tbuf.Count, rl = r_len[rid];
                    for (int j = 0; j < rl; j++) tbuf.Add(r_buf[r_off[rid] + j]);
                    toks.Add(new(ch, off, rl, false));
                }
            }
            i++;
        }

        var cur = new List<uint>(); int cur_fall = -1; bool pending_pause = false, has_out = false;
        void flush()
        {
            if (cur.Count == 0) return;
            if (has_out) output.Append(pending_pause ? '_' : '/');
            for (int k = 0; k < cur.Count; k++)
            {
                if (cur_fall > 0 && k == cur_fall) output.Append('\'');
                output.Append((char)cur[k]);
            }
            if (cur_fall > 0 && cur_fall == cur.Count) output.Append('\'');
            has_out = true; pending_pause = false; cur.Clear(); cur_fall = -1;
        }
        static bool is_small(uint c) => c == 0x30A1 || c == 0x30A3 || c == 0x30A5 || c == 0x30A7 || c == 0x30A9 || c == 0x30E3 || c == 0x30E5 || c == 0x30E7 || c == 0x30EE;
        for (int idx = 0; idx < toks.Count; idx++)
        {
            if (toks[idx].pause) { flush(); pending_pause = true; continue; }
            if (toks[idx].ch == '/') { flush(); continue; }
            if (toks[idx].len == 0) continue;
            uint ch = toks[idx].ch;
            uint cp_p = idx > 0 ? toks[idx - 1].ch : 0, cp_n = idx + 1 < toks.Count ? toks[idx + 1].ch : 0;
            int act = 0;
            hs[0] = GetContextKey(6, cp_p, ch, cp_n);
            hs[1] = GetContextKey(5, 0, ch, cp_n);
            hs[2] = GetContextKey(4, cp_p, ch, 0);
            for (int t = 0; t < 3; t++)
            {
                int pos = Array.BinarySearch(ac_keys, hs[t]);
                if (pos >= 0) { act = ac_vals[pos]; break; }
            }
            int is_head = (act >> 2) & 1, fall = act & 3;
            if (idx > 0 && cur.Count > 0 && (is_kanji((int)ch) || is_kata((int)ch)))
            {
                uint p = toks[idx - 1].ch;
                if (p == 0x306F || p == 0x304C || p == 0x3092 || p == 0x306B || p == 0x3067 || p == 0x3068 || p == 0x3078 || p == 0x3082) is_head = 1;
            }
            if (ch == 0x307E && idx + 1 < toks.Count && (toks[idx + 1].ch == 0x3059 || toks[idx + 1].ch == 0x3057)) fall = 1;
            else if (ch == 0x305B && idx > 0 && toks[idx - 1].ch == 0x307E && idx + 1 < toks.Count && toks[idx + 1].ch == 0x3093) fall = 1;
            if (is_head != 0 && cur.Count > 0) { flush(); pending_pause = false; }
            if (fall > 0 && cur_fall < 0)
            {
                int k = fall < toks[idx].len ? fall : toks[idx].len;
                if (k < toks[idx].len && is_small(tbuf[toks[idx].off + k])) k++;
                cur_fall = cur.Count + k;
            }
            for (int j = 0; j < toks[idx].len; j++) cur.Add(tbuf[toks[idx].off + j]);
        }
        flush();
        for (int i = s.Count - 1; i >= 0; i--)
        {
            if (s[i] == '?' || s[i] == 0xFF1F) { output.Append((char)0xFF1F); break; }
            if (s[i] == '!' || s[i] == 0xFF01) { output.Append((char)0xFF01); break; }
            if (s[i] != ' ' && s[i] != '\n' && s[i] != '\r') break;
        }
        return output.ToString();
    }
}
