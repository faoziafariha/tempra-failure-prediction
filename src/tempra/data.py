"""Synthetic fixtures and a strict, prepared-window JSONL interface."""
import json
import numpy as np

# Model token 0 = no new event; Google event type k -> token k + 1.
# Terminal events FAIL/FINISH/KILL/LOST are forbidden in prediction windows.
ALLOWED_TOKENS = {0, 1, 2, 3, 4, 5, 10, 11}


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


def load_jsonl(path):
    """Input labels and observation boundaries must be prepared upstream; see docs/data.md."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if len(rows) < 30:
        raise ValueError("At least 30 windows are required")
    x = np.asarray([r['resources'] for r in rows], dtype=np.float32)
    e = np.asarray([r['events'] for r in rows])
    y = np.asarray([r['label'] for r in rows], dtype=np.float32)
    cutoffs = np.asarray([r['cutoff'] for r in rows], dtype=np.float64)
    if x.ndim != 3 or x.shape[2] != 2 or x.shape[1] < 8 or e.shape != x.shape[:2]:
        raise ValueError("Expected equal-length resources [N,T,2] and events [N,T], T>=8")
    if not np.isfinite(x).all() or not np.isfinite(cutoffs).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Nonfinite features/cutoffs or invalid binary labels")
    if not np.isin(e, list(ALLOWED_TOKENS)).all():
        raise ValueError("Invalid or terminal event token; avoid outcome leakage")
    horizons = np.asarray([r['horizon'] for r in rows], dtype=float)
    if not np.isfinite(horizons).all() or (horizons <= 0).any() or len(set(horizons)) != 1:
        raise ValueError("All windows must share one finite positive prediction horizon")
    observed = np.asarray([r['observed_until'] for r in rows], dtype=float)
    if not np.isfinite(observed).all() or (observed < cutoffs + horizons).any():
        raise ValueError("Exclude right-censored windows without full outcome observation")
    return dict(resources=x, events=e.astype(np.int64), labels=y,
                groups=np.asarray([str(r['group']) for r in rows]), cutoffs=cutoffs,
                source="prepared-jsonl", horizon=float(horizons[0]))


def split(data):
    """Chronological boundaries; drop groups spanning boundaries instead of leaking them."""
    times, groups = data['cutoffs'], data['groups']
    boundaries = np.quantile(times, [.6, .8])
    bucket = np.searchsorted(boundaries, times, side="right")
    keep = np.ones(len(times), dtype=bool)
    for group in np.unique(groups):
        idx = groups == group
        if len(np.unique(bucket[idx])) > 1:
            keep[idx] = False
    # Purge labels whose future horizon reaches the next time partition.
    if 'horizon' in data:
        keep &= ((bucket == 2) | (times + data['horizon'] < np.where(
            bucket == 0, boundaries[0], boundaries[1])))
    indices = [np.flatnonzero((bucket == k) & keep) for k in range(3)]
    if any(len(i) < 2 or len(np.unique(data['labels'][i])) < 2 for i in indices):
        raise ValueError("Each chronological partition needs both classes and >=2 windows")
    return indices


def fit_scaler(x):
    mean = x.mean(axis=(0, 1))
    std = x.std(axis=(0, 1)).clip(1e-6)
    return mean, std
