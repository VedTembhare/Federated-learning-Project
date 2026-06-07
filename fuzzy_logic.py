

from __future__ import annotations
import sys
from typing import Callable, List, Tuple

Membership = Callable[[float], float]


def trapezoid(x: float, a: float, b: float, c: float, d: float) -> float:
    if x <= a or x >= d:
        return 0.0
    if a < x < b:
        return (x - a) / (b - a)
    if b <= x <= c:
        return 1.0
    if c < x < d:
        return (d - x) / (d - c)
    return 0.0


def triangle(x: float, a: float, b: float, c: float) -> float:
    if x <= a or x >= c:
        return 0.0
    if a < x < b:
        return (x - a) / (b - a)
    if b <= x < c:
        return (c - x) / (c - b)
    return 0.0


class FuzzyVariable:
    def __init__(self, name: str, terms: dict[str, Membership]):
        self.name = name
        self.terms = terms

    def fuzzify(self, value: float) -> dict[str, float]:
        return {term: func(value) for term, func in self.terms.items()}


class FuzzyRule:
    def __init__(self, antecedents: list[Tuple[FuzzyVariable, str]], consequence: Tuple[FuzzyVariable, str]):
        self.antecedents = antecedents
        self.consequence = consequence

    def evaluate(self, fuzzified_inputs: dict[str, dict[str, float]]) -> float:
        degrees = []
        for variable, term_name in self.antecedents:
            degrees.append(fuzzified_inputs[variable.name][term_name])
        return min(degrees)


class FuzzyController:
    def __init__(self, input_vars: list[FuzzyVariable], output_var: FuzzyVariable, rules: list[FuzzyRule]):
        self.input_vars = input_vars
        self.output_var = output_var
        self.rules = rules

    def infer(self, inputs: dict[str, float]) -> float:
        fuzzified_inputs = {var.name: var.fuzzify(value) for var, value in inputs.items()}
        output_activations: dict[str, float] = {term: 0.0 for term in self.output_var.terms}

        for rule in self.rules:
            strength = rule.evaluate(fuzzified_inputs)
            output_term = rule.consequence[1]
            output_activations[output_term] = max(output_activations[output_term], strength)

        return self.defuzzify(output_activations)

    def defuzzify(self, activations: dict[str, float]) -> float:
        sample_points = [i * 0.5 for i in range(0, 101)]
        numerator = 0.0
        denominator = 0.0

        for x in sample_points:
            aggregated = 0.0
            for term, membership in self.output_var.terms.items():
                degree = min(activations[term], membership(x))
                aggregated = max(aggregated, degree)
            numerator += x * aggregated
            denominator += aggregated

        return numerator / denominator if denominator != 0 else 0.0


def build_controller() -> FuzzyController:
    temperature = FuzzyVariable(
        "temperature",
        {
            "cold": lambda x: trapezoid(x, -5, -5, 10, 18),
            "comfortable": lambda x: triangle(x, 14, 22, 30),
            "hot": lambda x: trapezoid(x, 24, 30, 45, 45),
        },
    )

    humidity = FuzzyVariable(
        "humidity",
        {
            "dry": lambda x: trapezoid(x, 0, 0, 30, 45),
            "normal": lambda x: triangle(x, 35, 50, 65),
            "humid": lambda x: trapezoid(x, 55, 70, 100, 100),
        },
    )

    fan_speed = FuzzyVariable(
        "fan_speed",
        {
            "low": lambda x: trapezoid(x, 0, 0, 20, 40),
            "medium": lambda x: triangle(x, 30, 50, 70),
            "high": lambda x: trapezoid(x, 60, 80, 100, 100),
        },
    )

    rules = [
        FuzzyRule([(temperature, "cold"), (humidity, "dry")], (fan_speed, "low")),
        FuzzyRule([(temperature, "cold"), (humidity, "normal")], (fan_speed, "low")),
        FuzzyRule([(temperature, "cold"), (humidity, "humid")], (fan_speed, "medium")),
        FuzzyRule([(temperature, "comfortable"), (humidity, "dry")], (fan_speed, "low")),
        FuzzyRule([(temperature, "comfortable"), (humidity, "normal")], (fan_speed, "medium")),
        FuzzyRule([(temperature, "comfortable"), (humidity, "humid")], (fan_speed, "high")),
        FuzzyRule([(temperature, "hot"), (humidity, "dry")], (fan_speed, "medium")),
        FuzzyRule([(temperature, "hot"), (humidity, "normal")], (fan_speed, "high")),
        FuzzyRule([(temperature, "hot"), (humidity, "humid")], (fan_speed, "high")),
    ]

    return FuzzyController([temperature, humidity], fan_speed, rules)


def parse_inputs(args: list[str]) -> tuple[float, float]:
    if len(args) != 3:
        raise ValueError("Usage: python fuzzy_logic.py <temperature> <humidity>")
    return float(args[1]), float(args[2])


def main() -> None:
    try:
        temperature_value, humidity_value = parse_inputs(sys.argv)
    except ValueError as error:
        print(error)
        sys.exit(1)

    controller = build_controller()
    result = controller.infer({"temperature": temperature_value, "humidity": humidity_value})

    print(f"Input: temperature={temperature_value}, humidity={humidity_value}")
    print(f"Fuzzy output (fan speed): {result:.2f} / 100")
    print("Interpretation:")
    if result < 35:
        print("  -> Low fan speed")
    elif result < 70:
        print("  -> Medium fan speed")
    else:
        print("  -> High fan speed")


if __name__ == "__main__":
    main()
