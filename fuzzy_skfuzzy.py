

import numpy as np
import skfuzzy as fuzz


def build_temperature_fuzzy_sets():
    x_temperature = np.arange(0, 41, 1)

    cold = fuzz.trapmf(x_temperature, [0, 0, 10, 20])
    warm = fuzz.trimf(x_temperature, [15, 22, 30])
    hot = fuzz.trapmf(x_temperature, [25, 30, 40, 40])

    return x_temperature, cold, warm, hot


def describe_memberships(temperature: float):
    x_temperature, cold, warm, hot = build_temperature_fuzzy_sets()

    cold_degree = fuzz.interp_membership(x_temperature, cold, temperature)
    warm_degree = fuzz.interp_membership(x_temperature, warm, temperature)
    hot_degree = fuzz.interp_membership(x_temperature, hot, temperature)

    return {
        "temperature": temperature,
        "cold": float(cold_degree),
        "warm": float(warm_degree),
        "hot": float(hot_degree),
    }


def main():
    examples = [5, 18, 23, 32]
    for value in examples:
        memberships = describe_memberships(value)
        print(f"Temperature: {memberships['temperature']}°C")
        print(f"  Cold: {memberships['cold']:.3f}")
        print(f"  Warm: {memberships['warm']:.3f}")
        print(f"  Hot:  {memberships['hot']:.3f}\n")


if __name__ == "__main__":
    main()
