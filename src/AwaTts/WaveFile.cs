using System.Buffers.Binary;

namespace AwaTts;

internal static class WaveFile
{
    internal static void Write(Stream destination, ReadOnlySpan<float> samples)
    {
        int dataSize = checked(samples.Length * sizeof(short));
        Span<byte> header = stackalloc byte[44];
        "RIFF"u8.CopyTo(header);
        BinaryPrimitives.WriteInt32LittleEndian(header[4..], checked(36 + dataSize));
        "WAVEfmt "u8.CopyTo(header[8..]);
        BinaryPrimitives.WriteInt32LittleEndian(header[16..], 16);
        BinaryPrimitives.WriteInt16LittleEndian(header[20..], 1);
        BinaryPrimitives.WriteInt16LittleEndian(header[22..], 1);
        BinaryPrimitives.WriteInt32LittleEndian(header[24..], AwaSynthesizer.SampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(header[28..], AwaSynthesizer.SampleRate * sizeof(short));
        BinaryPrimitives.WriteInt16LittleEndian(header[32..], sizeof(short));
        BinaryPrimitives.WriteInt16LittleEndian(header[34..], 16);
        "data"u8.CopyTo(header[36..]);
        BinaryPrimitives.WriteInt32LittleEndian(header[40..], dataSize);
        destination.Write(header);

        Span<byte> buffer = stackalloc byte[4096];
        while (!samples.IsEmpty)
        {
            int count = Math.Min(samples.Length, buffer.Length / sizeof(short));
            for (int i = 0; i < count; i++)
            {
                float sample = Math.Clamp(samples[i], -1f, 1f);
                short pcm = (short)(sample * 32767f);
                BinaryPrimitives.WriteInt16LittleEndian(buffer[(i * sizeof(short))..], pcm);
            }
            destination.Write(buffer[..(count * sizeof(short))]);
            samples = samples[count..];
        }
    }
}
