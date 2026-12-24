"""Share of failed GPU-hours caught against the review budget, counted in jobs and in GPU-hours.
Reads the cached predictions of failbudget.clusters and writes aggregates only to docs/budget-curves.json."""
import json
from pathlib import Path

import numpy as np

from failbudget.clusters import CLUSTERS, predictions, prepare

CACHE, GRID = "runs/clusters", np.linspace(0, 1, 101)
MODELS = {"user failure rate": "User's failure rate", "lgbm, own": "LightGBM", "cost, own": "Cost model"}


def curve(p, spent, caught):
    """Flag jobs from the highest score down; the job crossing the budget counts in part."""
    order = np.argsort(-p, kind="stable")
    total = lambda v: np.r_[0, np.cumsum(v[order]) / v.sum()]
    return np.interp(GRID, total(spent), total(caught))


def main():
    data = prepare(CACHE, None, None)
    clusters = {}
    for c in CLUSTERS:
        test, fits = data[c].test, predictions(CACHE, {c: data[c]}, c)
        hours, y = np.array(data[c].hours[test]), np.array(data[c].y[test])
        clusters[c] = {budget: {label: np.mean([curve(p, spent, hours * y) for p in fits[key]], 0).tolist()
                                for key, label in MODELS.items()}
                       for budget, spent in (("jobs", np.ones(len(test))), ("gpu_hours", hours))}
    mean = {b: {m: np.mean([clusters[c][b][m] for c in CLUSTERS if c != "kalos"], 0).tolist() for m in MODELS.values()}
            for b in ("jobs", "gpu_hours")}
    out = dict(budget_share=GRID.tolist(), mean_without_kalos=mean, clusters=clusters)
    Path("docs/budget-curves.json").write_text(json.dumps(out, indent=None) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
