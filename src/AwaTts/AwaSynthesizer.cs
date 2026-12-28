using System.Text;

namespace AwaTts;

/// <summary>Reusable, offline Japanese speech synthesizer.</summary>
public sealed class AwaSynthesizer
{
    public const int SampleRate = 24000;

    private readonly Engine.Model _voice;
    private readonly JapaneseReadingModel? _readingModel;

    public AwaSynthesizer(ReadOnlySpan<byte> voiceModel, JapaneseReadingModel? readingModel = null)
    {
        _voice = new Engine.Model();
        try
        {
            if (!_voice.Load(voiceModel))
                throw new InvalidDataException("Unsupported or incomplete Awa voice model.");
        }
        catch (Exception ex) when (ex is IndexOutOfRangeException or ArgumentOutOfRangeException)
        {
            throw new InvalidDataException("Incomplete Awa voice model.", ex);
        }
        _readingModel = readingModel;
    }

    public static AwaSynthesizer Load(string voiceModelPath, string? readingModelPath = null)
        => new(File.ReadAllBytes(voiceModelPath),
            readingModelPath is null ? null : JapaneseReadingModel.Load(readingModelPath));

    /// <summary>Returns normalized mono PCM samples at 24 kHz.</summary>
    public float[] Synthesize(string text, VocoderTier tier = VocoderTier.HighQuality)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (tier is < VocoderTier.Apu or > VocoderTier.HighQuality)
            throw new ArgumentOutOfRangeException(nameof(tier));

        foreach (Rune rune in text.EnumerateRunes())
        {
            if (RequiresReadingModel(rune.Value))
            {
                if (_readingModel is null)
                    throw new ArgumentException("Kanji and alphanumeric input require an AG2U reading model.", nameof(text));

                text = _readingModel.GetReading(text);
                break;
            }
        }

        return Engine.Synthesize(_voice, text, tier)
            ?? throw new ArgumentException("The input has no speakable kana.", nameof(text));
    }

    /// <summary>Writes a 16-bit mono PCM WAV to the current position, leaving the stream open.</summary>
    public void WriteWave(string text, Stream destination, VocoderTier tier = VocoderTier.HighQuality)
    {
        ArgumentNullException.ThrowIfNull(destination);
        WaveFile.Write(destination, Synthesize(text, tier));
    }

    private static bool RequiresReadingModel(int value)
        => value is (>= 0x4e00 and <= 0x9fff) or 0x3005
            or (>= '0' and <= '9') or (>= 'A' and <= 'Z') or (>= 'a' and <= 'z')
            or (>= 0xff10 and <= 0xff19) or (>= 0xff21 and <= 0xff3a) or (>= 0xff41 and <= 0xff5a);
}
