// Ported from awa-tts (Copyright 2026 awa-tts contributors).
// SPDX-License-Identifier: Apache-2.0
namespace AwaTts;

internal static partial class Engine
{
    internal readonly record struct PackedStack(float[] Depthwise, float[] Input, float[] Output, int KernelSize);
    internal readonly record struct SpectralBand(float[] Weights, float[] Basis, (int Index, float Fraction)[] Interpolation);

    private static readonly float[,] ArticulatoryFeatures = CreateArticulatoryFeatures();

    private static float[,] CreateArticulatoryFeatures()
    {
        var features = new float[VOCAB, N_ART];
        BuildArticulatoryFeatures(features);
        return features;
    }

    internal sealed partial class Model
    {
        internal readonly float[] BaseDurations = new float[VOCAB];
        internal float[] Film = [];
        internal PackedStack Encoder;
        internal PackedStack Decoder;
        internal SpectralBand HarmonicBand;
        internal SpectralBand NoiseBand;

        private void PrepareInference()
        {
            int dimensions = c.D;
            int filmRows = 2 * (c.el + c.dl);
            ExpandBaseDurations(base_dur, BaseDurations);
            Film = new float[filmRows * dimensions];
            for (int i = 0; i < filmRows; i++)
            {
                for (int d = 0; d < dimensions; d++)
                {
                    float sum = 0;
                    for (int r = 0; r < c.gb_r; r++)
                        sum += gb_u[i * c.gb_r + r] * gb_v[r * dimensions + d];
                    Film[i * dimensions + d] = sum;
                }
            }

            if (c.sep)
            {
                Encoder = PackStack(dimensions, c.eh, c.ek, edw, ew1, ew2);
                Decoder = PackStack(dimensions, c.dh, c.dk, ddw, dw1, dw2);
            }
            else
            {
                Encoder = Decoder = PackStack(dimensions, c.dh, c.dk, dw, w1, w2);
            }

            HarmonicBand = PrepareBand(out_v, dimensions, c.ch, N_BINS_H, has_coart_prior ? 64 : 0, true);
            NoiseBand = PrepareBand(out_n, dimensions, c.cn, N_BINS_N, has_coart_prior ? 32 : 0, false);

            // The packed parameters are the only layout used during synthesis.
            dw = w1 = w2 = edw = ew1 = ew2 = ddw = dw1 = dw2 = gb_u = gb_v = out_v = out_n = [];
        }
    }

    private static PackedStack PackStack(int dimensions, int hidden, int kernel, float[] dw, float[] w1, float[] w2)
    {
        // Store depthwise taps and feed-forward neurons in the order used by the inner loops.
        var depthwise = new float[dw.Length];
        for (int tap = 0; tap < kernel; tap++)
            for (int d = 0; d < dimensions; d++)
                depthwise[tap * dimensions + d] = dw[d * kernel + tap];

        var input = new float[w1.Length];
        var output = new float[w2.Length];
        int active = 0;
        for (int neuron = 0; neuron < hidden; neuron++)
        {
            bool hasInput = false;
            bool hasOutput = false;
            for (int d = 0; d < dimensions; d++)
            {
                hasInput |= w1[d * hidden + neuron] != 0;
                hasOutput |= w2[neuron * dimensions + d] != 0;
            }
            if (!hasInput || !hasOutput) continue;

            for (int d = 0; d < dimensions; d++)
                input[active + d] = w1[d * hidden + neuron];
            w2.AsSpan(neuron * dimensions, dimensions).CopyTo(output.AsSpan(active));
            active += dimensions;
        }
        Array.Resize(ref input, active);
        Array.Resize(ref output, active);
        return new(depthwise, input, output, kernel);
    }

    private static SpectralBand PrepareBand(float[] source, int dimensions, int coefficients, int bins,
        int melBins, bool harmonic)
    {
        var weights = new float[source.Length];
        for (int k = 0; k < coefficients; k++)
        {
            float scale = harmonic
                ? (k == 0 ? 3.0f : 1.5f / (1 + 0.25f * k))
                : (k == 0 ? 2.5f : 1.2f / (1 + 0.28f * k));
            for (int d = 0; d < dimensions; d++)
                weights[k * dimensions + d] = source[d * coefficients + k] * scale;
        }

        int basisBins = melBins == 0 ? bins : melBins;
        var basis = new float[coefficients * basisBins];
        double melMax = Numeric.LogOnePlus(12000.0 / 700.0);
        for (int b = 0; b < basisBins; b++)
        {
            double mel = melBins == 0
                ? Numeric.LogOnePlus((12000.0 * b / (bins - 1)) / 700.0) / melMax
                : (double)b / (melBins - 1);
            for (int k = 0; k < coefficients; k++)
                basis[k * basisBins + b] = (float)Math.Cos(k * (mel * PI));
        }

        var interpolation = new (int, float)[melBins == 0 ? 0 : bins];
        for (int b = 0; b < interpolation.Length; b++)
        {
            double position = Numeric.LogOnePlus((12000.0 * b / (bins - 1)) / 700.0) / melMax * (melBins - 1);
            int index = Math.Min((int)position, melBins - 2);
            interpolation[b] = (index, (float)(position - index));
        }
        return new(weights, basis, interpolation);
    }
}
