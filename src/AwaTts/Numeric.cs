namespace AwaTts;

internal static class Numeric
{
    internal static float Sqrt(float value) => MathF.Sqrt(value);
    internal static double Sqrt(double value) => Math.Sqrt(value);
    internal static float Exp(float value) => MathF.Exp(value);
    internal static double Exp(double value) => Math.Exp(value);
    internal static float ExpMinusOne(float value) => (float)(Math.Exp(value) - 1);
    internal static double ExpMinusOne(double value) => Math.Exp(value) - 1;
    internal static float LogOnePlus(float value) => (float)Math.Log(1.0 + value);
    internal static double LogOnePlus(double value) => Math.Log(1.0 + value);
    internal static double Log(double value) => Math.Log(value);
    internal static double Log10(double value) => Math.Log10(value);
    internal static double Pow(double value, double power) => Math.Pow(value, power);
    internal static float Floor(float value) => MathF.Floor(value);
    internal static double Floor(double value) => Math.Floor(value);
    internal static float Abs(float value) => MathF.Abs(value);
    internal static int Abs(int value) => Math.Abs(value);
    internal static double Sin(double value) => Math.Sin(value);
    internal static double Cos(double value) => Math.Cos(value);
    internal static long RoundToInteger(double value) => (long)Math.Round(value, MidpointRounding.AwayFromZero);
}
