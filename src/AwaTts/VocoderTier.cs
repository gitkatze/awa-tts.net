namespace AwaTts;

/// <summary>The waveform synthesis algorithm used to render acoustic frames.</summary>
public enum VocoderTier
{
    Apu = 1,
    Microcontroller = 2,
    HighQuality = 3
}
