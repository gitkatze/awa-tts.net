// Ported from awa-tts (Copyright 2026 awa-tts contributors).
// SPDX-License-Identifier: Apache-2.0
namespace AwaTts;

internal static partial class Engine
{
    private readonly record struct A26Tensor(float[] Values, int Columns, int ScaleGroup,
        float ScaleRatio, bool ColumnMajor = false, bool HasScaleSlope = false);

    internal sealed partial class Model
    {
        private static readonly float[,] BiEma =
        {
            { 0, 0, 0, 0.55f, 0.27f, 0.12f, 0.06f },
            { 0.06f, 0.12f, 0.27f, 0.55f, 0, 0, 0 },
            { 0, 0, 0, 0.36f, 0.28f, 0.21f, 0.15f },
            { 0.15f, 0.21f, 0.28f, 0.36f, 0, 0, 0 },
            { 0.05f, 0.12f, 0.21f, 0.24f, 0.21f, 0.12f, 0.05f },
            { 0, 0, -0.50f, 0, 0.50f, 0, 0 },
            { 0, 0, -0.35f, 0.70f, -0.35f, 0, 0 },
            { 0, 0, 0.20f, 0.60f, 0.20f, 0, 0 },
            { 0, 0, 0, 0.70f, 0.30f, 0, 0 },
            { 0, 0, 0.30f, 0.70f, 0, 0, 0 },
            { -0.25f, -0.25f, 0, 0, 0, 0.25f, 0.25f },
            { 0.02f, 0.08f, 0.20f, 0.40f, 0.20f, 0.08f, 0.02f }
        };

        private static readonly float[,] DepthwiseBasis =
        {
            { 0, 0, 0, 0.35f, 0.30f, 0.20f, 0.15f },
            { 0.15f, 0.20f, 0.30f, 0.35f, 0, 0, 0 },
            { 0, -0.25f, -0.25f, 0, 0.25f, 0.25f, 0 }
        };

        private bool LoadA26(ReadOnlySpan<byte> data)
        {
            int variant = data[3];
            if (variant > 2)
                return false;

            bool learnedDepthwise = variant >= 1;
            bool orthogonalCore = variant == 2;
            c = new(false, 12, 20, 20, 4, 8, 7, 7, 6, 14, 6, 12);
            int dimensions = c.D;
            int hidden = c.dh;
            int harmonics = c.ch;
            int noise = c.cn;
            const int inputRank = 2;

            int offset = 4;
            durb[0] = DecodeLinearByte(data[offset++], 0, 3.5f);
            durb[1] = DecodeLinearByte(data[offset++], -3, 3);
            f0_bias = DecodeLinearByte(data[offset++], 0, 2);
            float[] melDc =
            [
                DecodeLinearByte(data[offset++], -9, 0),
                DecodeLinearByte(data[offset++], -9, 0)
            ];
            float warp = DecodeLinearByte(data[offset++], -0.25f, 0.25f);
            float tilt = DecodeLinearByte(data[offset++], -3, 3);
            float curve = DecodeLinearByte(data[offset++], -2.5f, 2.5f);
            float contrast = DecodeLinearByte(data[offset++], 0.4f, 1.8f);
            DecodeLinearNibbles(data[offset++], 0.3f, 5, f0_tau);
            DecodeLinearNibbles(data[offset++], 0, 1.6f, alpha_prior);
            DecodeLinearNibbles(data[offset++], 0, 2, alpha_pros);

            double amplitude = (sbyte)data[offset++] * (8.0 / 127.0);
            byte phaseParams = data[offset++];
            double phaseStep = (phaseParams & 15) / 15.0 * (PI * 0.55);
            double phaseOrigin = -PI * 0.5 + (phaseParams >> 4) / 15.0 * PI;
            for (int k = 0; k < c.n_phase; k++)
                glottal_phase[k] = (float)(amplitude * Math.Cos(phaseStep * k + phaseOrigin) * Math.Exp(-0.20 * k));

            Span<float> scales = stackalloc float[5];
            for (int i = 0; i < scales.Length; i++)
                scales[i] = MathF.Exp((sbyte)data[offset++] * LOG_STEP_B);
            float harmonicScaleSlope = DecodeLinearByte(data[offset++], -0.8f, 0.8f);
            float coreScale = orthogonalCore ? DecodeLinearByte(data[offset++], 0, 0.6f) : 0;

            Span<long> zeroContext = stackalloc long[N_SYM + 1];
            Span<long> nonzeroContext = stackalloc long[N_SYM + 1];
            BuildWeightCdf(data[offset++], data[offset++], zeroContext);
            BuildWeightCdf(data[offset++], data[offset++], nonzeroContext);
            if (offset >= data.Length)
                return false;

            var melAc = new float[harmonics + noise];
            var film = new float[3 * 2 * dimensions];
            var depthwiseMix = new float[dimensions * 3];
            var inputLeft = new float[(N_ART + N_PROS) * inputRank];
            var inputRight = new float[inputRank * dimensions];
            pos = new float[4 * dimensions];
            dur_w = new float[dimensions * 2];
            f0_h = new float[dimensions * 3];
            f0_d = new float[dimensions];
            out_v = new float[dimensions * harmonics];
            out_n = new float[dimensions * noise];
            w1 = new float[dimensions * hidden];
            w2 = new float[hidden * dimensions];

            // A26 packs quantized tensors in export order, with several matrices column-major.
            List<A26Tensor> tensors =
            [
                new(melAc, 1, 0, 0.55f),
                new(f0_lin, 3, 0, 0.45f, ColumnMajor: true),
                new(dur_w, 2, 0, 0.70f, ColumnMajor: true),
                new(f0_h, 3, 0, 0.65f, ColumnMajor: true),
                new(f0_d, 1, 0, 0.50f),
                new(film, 2 * dimensions, 1, 1),
                new(pos, dimensions, 1, 1.25f)
            ];
            if (learnedDepthwise)
                tensors.Add(new(depthwiseMix, 3, 1, 0.65f, ColumnMajor: true));
            tensors.AddRange([
                new(inputLeft, inputRank, 2, 0.75f, ColumnMajor: true),
                new(inputRight, dimensions, 2, 1.10f),
                new(w1, hidden, 2, 1, ColumnMajor: true),
                new(out_v, harmonics, 3, 1, ColumnMajor: true, HasScaleSlope: true),
                new(out_n, noise, 4, 1, ColumnMajor: true)
            ]);

            var weights = new short[tensors.Sum(tensor => tensor.Values.Length)];
            DecodeWeights(data[offset..], weights.Length, zeroContext, weights, nonzeroContext);
            int weight = 0;
            foreach (A26Tensor tensor in tensors)
            {
                float scale = scales[tensor.ScaleGroup] * tensor.ScaleRatio;
                if (!tensor.ColumnMajor)
                {
                    for (int i = 0; i < tensor.Values.Length; i++)
                        tensor.Values[i] = weights[weight++] * scale;
                    continue;
                }

                for (int column = 0; column < tensor.Columns; column++)
                {
                    float columnScale = tensor.HasScaleSlope
                        ? scale * MathF.Exp(harmonicScaleSlope * ((float)column / (tensor.Columns - 1)))
                        : scale;
                    for (int i = column; i < tensor.Values.Length; i += tensor.Columns)
                        tensor.Values[i] = weights[weight++] * columnScale;
                }
            }

            int inputSize = N_ART + N_PROS;
            in_proj = new float[inputSize * dimensions];
            for (int i = 0; i < inputSize; i++)
            {
                for (int d = 0; d < dimensions; d++)
                {
                    float residual = 0;
                    for (int rank = 0; rank < inputRank; rank++)
                        residual += inputLeft[i * inputRank + rank] * inputRight[rank * dimensions + d];
                    in_proj[i * dimensions + d] = DctCore(i, d, inputSize) + residual;
                }
            }

            dw = new float[dimensions * c.dk];
            for (int d = 0; d < dimensions; d++)
            {
                for (int k = 0; k < c.dk; k++)
                {
                    float value = BiEma[d, k];
                    if (learnedDepthwise)
                    {
                        for (int basis = 0; basis < 3; basis++)
                            value += depthwiseMix[d * 3 + basis] * DepthwiseBasis[basis, k];
                    }
                    dw[d * c.dk + k] = value;
                }
            }

            for (int j = 0; j < hidden; j++)
            {
                float sign = j < hidden / 2 ? 1 : -1;
                for (int d = 0; d < dimensions; d++)
                {
                    int index = d * hidden + j;
                    if (orthogonalCore)
                        w1[index] += coreScale * DctCore(d, j, dimensions);
                    w2[j * dimensions + d] = sign * w1[index];
                }
            }

            FoldChebyshevFilm(c.el + c.dl, dimensions, film);
            FoldDurationPrior();
            FoldMelMean(melAc, melDc);
            BuildMelSpectralPrior(ref prior_sh64, ref prior_sn32);
            ApplySpeakerWarp(prior_sh64, 64, warp, tilt, curve, contrast);
            ApplySpeakerWarp(prior_sn32, 32, warp * 0.6f, tilt * 0.4f, curve * 0.4f,
                1 + 0.5f * (contrast - 1));
            prior_h = ProjectMelPrior(prior_sh64, 64, harmonics);
            prior_n = ProjectMelPrior(prior_sn32, 32, noise);
            has_coart_prior = true;
            has_spring_prior = true;
            return true;
        }
    }

    private static float DecodeLinearByte(byte value, float min, float max)
        => min + (value / 255.0f) * (max - min);

    private static void DecodeLinearNibbles(byte value, float min, float max, Span<float> destination)
    {
        destination[0] = min + ((value & 15) / 15.0f) * (max - min);
        destination[1] = min + ((value >> 4) / 15.0f) * (max - min);
    }

    private static float DctCore(int row, int column, int rows)
        => (float)(Math.Cos(PI * (row + 0.5) * (column + 0.5) / rows) * Math.Sqrt(2.0 / rows));

    private static void ApplySpeakerWarp(Span<float> table, int bins, float warp, float tilt, float curve, float contrast)
    {
        Span<float> warped = stackalloc float[bins];
        double last = bins - 1;
        for (int id = 0; id < VOCAB; id++)
        {
            Span<float> row = table.Slice(id * bins, bins);
            double mean = 0;
            for (int m = 0; m < bins; m++)
            {
                double index = Math.Clamp(m + last * warp * Math.Sin(m / last * PI), 0, last - 1e-4);
                int left = (int)index;
                float fraction = (float)(index - left);
                warped[m] = row[left] * (1 - fraction) + row[left + 1] * fraction;
                mean += warped[m];
            }

            float average = (float)(mean / bins);
            for (int m = 0; m < bins; m++)
            {
                float position = (float)(m / last - 0.5);
                float curvature = position * position - 1.0f / 12.0f;
                row[m] = average + contrast * (warped[m] - average) + tilt * position + curve * curvature;
            }
        }
    }

    private static float[] ProjectMelPrior(ReadOnlySpan<float> mel, int bins, int coefficients)
    {
        double[] pseudoInverse = BuildDctPseudoInverse(coefficients, bins);
        var result = new float[VOCAB * coefficients];
        for (int id = 0; id < VOCAB; id++)
        {
            for (int k = 0; k < coefficients; k++)
            {
                double sum = 0;
                for (int m = 0; m < bins; m++)
                    sum += mel[id * bins + m] * pseudoInverse[k * bins + m];
                result[id * coefficients + k] = (float)sum;
            }
        }
        return result;
    }
}
