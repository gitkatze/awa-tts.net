using AwaTts;
using System.Text;

Console.OutputEncoding = Encoding.UTF8;
Console.InputEncoding = Encoding.UTF8;
const string usage = """
    Usage:
      awa-tts [--g2p MODEL.ag2u] [--tier 1|2|3] VOICE_MODEL TEXT|- OUTPUT.wav
      awa-tts --reading MODEL.ag2u TEXT|-
    """;

if (args is ["--help"] or ["-h"])
{
    Console.WriteLine(usage);
    return 0;
}

try
{
    if (args is ["--reading", var modelPath, var text])
    {
        Console.WriteLine(JapaneseReadingModel.Load(modelPath).GetReading(ReadText(text)));
        return 0;
    }

    var tier = VocoderTier.HighQuality;
    string? g2p = null;
    int index = 0;
    while (index < args.Length - 3)
    {
        if (args[index] == "--g2p" && g2p is null)
            g2p = args[index + 1];
        else if (args[index] == "--tier" && int.TryParse(args[index + 1], out int value) && value is >= 1 and <= 3)
            tier = (VocoderTier)value;
        else
            break;
        index += 2;
    }

    if (args.Length - index != 3)
    {
        Console.Error.WriteLine(usage);
        return 2;
    }

    var synthesizer = AwaSynthesizer.Load(args[index], g2p);
    // Synthesize before creating the destination, so input errors preserve an existing file.
    using var wave = new MemoryStream();
    synthesizer.WriteWave(ReadText(args[index + 1]), wave, tier);
    using var output = File.Create(args[index + 2]);
    wave.Position = 0;
    wave.CopyTo(output);
    return 0;
}
catch (Exception ex) when (ex is IOException or InvalidDataException or ArgumentException or UnauthorizedAccessException)
{
    Console.Error.WriteLine(ex.Message);
    return 1;
}

static string ReadText(string value) => value == "-" ? Console.In.ReadToEnd() : value;
