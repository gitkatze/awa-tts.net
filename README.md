# awa-tts.net

[awa-tts](https://github.com/sizumita/awa-tts) の日本語音声合成エンジンを、.NET 10 向けに C# へ移植したものです。標準ライブラリだけでオフライン推論でき、出力は 24 kHz、モノラルです。

## CLI のダウンロードと起動

[最新版のモデル同梱 CLI ZIP をダウンロード](https://github.com/gitkatze/awa-tts.net/releases/latest/download/awa-tts-net.zip)

[.NET 10 ランタイム](https://dotnet.microsoft.com/ja-jp/download/dotnet/10.0) をインストールし、ZIP を展開したフォルダで次を実行します。

```powershell
dotnet awa-tts.dll --help
dotnet awa-tts.dll --g2p models/awa-g2p-5kb.ag2u models/awa-voice-2kb.k2fn "今日もいい天気ですね。" out.wav
```

## ソースから実行

```powershell
dotnet build -c Release

# 2,016 B の高音質モデルと 5,619 B の AG2U モデルで漢字混じり文を合成
dotnet run --project src/AwaTts.Cli -c Release -- --g2p models/awa-g2p-5kb.ag2u models/awa-voice-2kb.k2fn "今日もいい天気ですね。" out.wav

# 500 B の極小音声モデルでかな入力を合成
dotnet run --project src/AwaTts.Cli -c Release -- models/awa-voice-500b.a5hf "きょうもいいてんきですね。" out-500b.wav

# 252 B の実験モデルでかな入力を合成
dotnet run --project src/AwaTts.Cli -c Release -- models/awa-voice-252b.a26 "きょうもいいてんきですね。" out-252b.wav

# 読みとアクセント記号だけを表示
dotnet run --project src/AwaTts.Cli -c Release -- --reading models/awa-g2p-5kb.ag2u "音声合成を試します。"
```

`--tier 3` は既定の FFT ボコーダーです。`--tier 2` は 64 サンプルのウェーブテーブル、`--tier 1` は 32 サンプルの APU 方式で、どちらも FFT を使わずに合成します。入力テキストに `-` を指定すると UTF-8 の標準入力から読み込みます。

Tier 2 はメルケプストラムの変化が小さい区間で最大 3 フレームをまとめ、ウェーブテーブルとノイズフィルターの係数を区間ごとに計算します。

かなを直接渡す場合は、`'` でアクセントの下がり目、`/` で句の区切り、`_` でポーズを指定できます。漢字や英数字を含む入力には `--g2p` を指定します。漢字の読みは AG2U モデルに収録された語彙とルールに依存します。

## C# から使う

プロジェクトから `src/AwaTts/AwaTts.csproj` を参照します。

```csharp
using AwaTts;

var tts = AwaSynthesizer.Load(
    "models/awa-voice-2kb.k2fn",
    "models/awa-g2p-5kb.ag2u");

float[] pcm = tts.Synthesize("音声合成を試します。");
using var wav = File.Create("out.wav");
tts.WriteWave("今日もいい天気ですね。", wav);
```

`Synthesize` は 24 kHz のモノラル `float[]` を返します。`WriteWave` は呼び出し元が渡したストリームに 16-bit PCM WAV を書き込みます。モデルのバイト列をコンストラクターに渡すこともできます。

## 自動ビルド

[GitHub Actions](.github/workflows/build.yml) は、`main` への push とプルリクエストで Windows・Linux・macOS（Intel）の Release ビルドと WAV 生成を確認します。成功した実行の Artifacts から `awa-tts-net` をダウンロードできます。展開先で `dotnet awa-tts.dll --help` を実行すると使い方を表示します。

`v1.2.3` や `v1.2.3-preview.1` 形式のタグを push すると、タグのバージョンでビルドし、全環境の確認後にモデル同梱の CLI ZIP を [GitHub Releases](https://github.com/gitkatze/awa-tts.net/releases) に添付します。ZIP からは PDB を除外しています。プレリリース識別子を含むタグは GitHub でもプレリリースになります。

リリースノートには、タグ時点の `NOTICE` に記録された本家コミットへのリンクと、前の安定版タグ以降のコミット件名が自動で入ります。

タグなしの .NET ビルドでは、移植元のリビジョンを含むバージョンを使います。

## 同梱モデル

| ファイル | サイズ |
| --- | ---: |
| `awa-voice-252b.a26` | 252 B |
| `awa-voice-500b.a5hf` | 500 B |
| `awa-voice-754b.a5v2` | 754 B |
| `awa-voice-2kb.k2fn` | 2,016 B |
| `awa-voice-2kb-s1.k2fn` | 2,033 B |
| `awa-g2p-5kb.ag2u` | 5,619 B |
| `awa-g2p.ag2u` | 6,377 B |

同梱モデルは移植元と同一です。表はモデルファイル単体のサイズで、実行には .NET 10 ランタイムが必要です。音声ローダーは `A26`、`A5HF`、`A5V2`、`K2FN`、`K2V2` に対応しています。

## 謝辞とライセンス

このリポジトリの C#/.NET 移植版は、移植、上流への追従、テスト、CI・リリース設定、ドキュメントを含め、全体を [OpenAI Codex](https://github.com/codex) が実装・整備しました。

軽量な日本語音声合成エンジンとモデルを開発し、公開してくださった sizumita さんに感謝します。[オリジナルの awa-tts](https://github.com/sizumita/awa-tts)

awa-tts は kome-tts と chibi-tts に着想を得たプロジェクトです。kome-tts の satoru-net さん、chibi-tts の Sakasegawa さん、Muhammed Nazeem さん、そして両プロジェクトのコントリビューターの皆さんにも感謝します。[kome-tts](https://github.com/satoru-net/kome-tts) · [chibi-tts](https://github.com/simulacra-inc/chibi-tts) · [awa-tts の README](https://github.com/sizumita/awa-tts#クレジットライセンス)

このプロジェクトは awa-tts の音声合成と、単体で動作する AG2U 読み変換を C# に移植したものです。コードと同梱モデルは [Apache-2.0](LICENSE) で配布します。移植元と著作権表示は [NOTICE](NOTICE) に記載しています。
