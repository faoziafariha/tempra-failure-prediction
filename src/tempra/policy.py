import math


def recommend(probability, thresholds=(0.3, 0.5, 0.7, 0.9)):
    """Illustrative bands only; never executes infrastructure actions."""
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Probability must be finite and between zero and one")
    if len(thresholds) != 4 or not all(0 < t < 1 for t in thresholds) or not all(
        a < b for a, b in zip(thresholds, thresholds[1:])
    ):
        raise ValueError("Provide four strictly increasing thresholds within (0,1)")
    actions = ["Routine monitoring", "Increase monitoring", "Consider saving task state",
               "Review workload migration", "Investigate node; review isolation"]
    band = sum(probability >= t for t in thresholds)
    return {"risk_band": band, "recommendation": actions[band], "executed": False,
            "requires_operator_review": band >= 2}
