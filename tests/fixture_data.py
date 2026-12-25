"""Generated arrays for unit tests only. Never used for reported results."""
import json

import numpy as np


def synthetic(n=900, steps=32, seed=42):
    if n < 30 or steps < 8:
        raise ValueError("Use at least 30 windows and 8 steps")
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, .3, n).astype(np.float32)
    severity = np.clip(rng.normal(.35 + .25 * y, .15), 0, 1)
    x = rng.normal(.3, .09, (n, steps, 2))
    ramp = np.linspace(0, 1, steps)
    x += severity[:, None, None] * ramp[None, :, None] * np.array([.4, .55])
    x = np.clip(x, 0, 1.5).astype(np.float32)
    events = np.zeros((n, steps), dtype=np.int64)
    events[:, 0] = 4  # SCHEDULE
    for i in range(n):
        updates = rng.random(steps - 1) < (.02 + .2 * severity[i])
        events[i, 1:][updates] = 11  # UPDATE_RUNNING
    return dict(resources=x, events=events, labels=y, groups=np.arange(n).astype(str),
                cutoffs=np.arange(n, dtype=np.float64), source="synthetic")


def write_jsonl(path, data):
    with open(path, "w", encoding="utf-8") as f:
        for i in range(len(data["labels"])):
            f.write(json.dumps(dict(
                group=str(data["groups"][i]), cutoff=float(data["cutoffs"][i]), horizon=.5,
                observed_until=float(data["cutoffs"][i]) + 1, resources=data["resources"][i].tolist(),
                events=data["events"][i].tolist(), label=int(data["labels"][i]))) + "\n")
