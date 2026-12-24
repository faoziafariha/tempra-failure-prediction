"""Six-cluster benchmark: will a GPU job fail, and which failures cost the most?

Data: AcmeTrace (Seren, Kalos; 2023) and Helios (Earth, Saturn, Uranus, Venus; 2020), both CC BY 4.0.
For each cluster, a model is trained on its own data, on all six pooled, or on the other five.

  python -m failbudget.clusters --models logistic lgbm cost sequence   # fits are cached in runs/clusters
  python -m failbudget.clusters --report docs/cluster-results.json   # scores the cached test predictions
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from .acme import EPOCH, FAILED, chronological, features, fit_cost, fit_gbm, load_jobs, moments, top_share
from .model import SequenceModel

ACME, HELIOS = ("seren", "kalos"), ("earth", "saturn", "uranus", "venus")
CLUSTERS, TRAINING, SEEDS = ACME + HELIOS, ("own", "pooled", "others"), (0, 1, 2)
SIZES = {"1 GPU": (1, 1), "2-7 GPUs": (2, 7), "8+ GPUs": (8, np.inf)}
MODELS = ("logistic", "lgbm", "cost", "lgbm_history", "sequence")
TOP, BUDGET, STEPS = (.01, .05, .10), .25, 20


def load(cluster, acme, helios):
    """Same columns for both traces. Helios times carry no zone; we read them as China time."""
    if cluster in ACME:
        jobs = load_jobs(acme, cluster)
    else:
        jobs = pd.read_csv(Path(helios) / cluster.title() / "cluster_log.csv", low_memory=False)
        jobs = jobs[(jobs.gpu_num > 0) & ~jobs.state.isin(["RUNNING", "SUSPENDED"])].copy()
        for name in ("submit", "end"):
            times = pd.to_datetime(jobs[f"{name}_time"]).dt.tz_localize("Asia/Shanghai")
            jobs[f"{name}_s"] = (times - EPOCH).dt.total_seconds()
        jobs["gpu_time"] = jobs.duration * jobs.gpu_num
        jobs["failed"] = jobs.state.isin(FAILED).astype(int)
        jobs = jobs.sort_values("submit_s", kind="stable").reset_index(drop=True)
    jobs["type"] = "Other"  # Helios has no job type, so no cluster may use it
    jobs["cancelled"] = jobs.state.str.startswith("CANCEL").astype(int)
    jobs["day"] = ((jobs.submit_s + 8 * 3600) // 86400).astype(int)
    return jobs[["user", "gpu_num", "node_num", "cpu_num", "type", "duration", "gpu_time", "failed", "cancelled",
                 "submit_s", "end_s", "day"]]


def histories(jobs, steps=STEPS):
    """Row numbers of each user's last `steps` jobs that ENDED strictly before this submission.

    Oldest first, right-aligned, -1 = no such job.
    """
    submit, end = jobs.submit_s.to_numpy(), jobs.end_s.to_numpy()
    out = np.full((len(jobs), steps), -1, np.int32)
    for rows in jobs.groupby("user", sort=False).indices.values():
        finished = rows[np.argsort(end[rows], kind="stable")]
        known = np.searchsorted(end[finished], submit[rows], side="left")
        index = known[:, None] + np.arange(-steps, 0)
        out[rows] = np.where(index >= 0, finished[index.clip(0)], -1)
    return out


class Cluster:
    """Plain arrays, one entry per job, so they can be memory-mapped and shared between processes."""
    def __init__(self, jobs):
        x = features(jobs)
        x = x.drop(columns=[c for c in x if c.startswith("type_")])
        self.columns, self.x = np.array(list(x)), x.to_numpy(np.float32)
        self.history = histories(jobs)
        self.users, self.user = np.unique(jobs.user.to_numpy(str), return_inverse=True)
        self.submit, self.end, self.day = jobs.submit_s.to_numpy(), jobs.end_s.to_numpy(), jobs.day.to_numpy()
        self.gpus, self.duration = jobs.gpu_num.to_numpy(), jobs.duration.to_numpy()
        self.y, self.hours = jobs.failed.to_numpy(), (jobs.gpu_time / 3600).to_numpy()
        self.lost = self.hours * self.y
        self.train, self.val, self.test = chronological(jobs)
        self.log_gpus = np.log1p(jobs.gpu_num.to_numpy(np.float32)) / 2
        self.log_time = np.log1p(jobs.duration.to_numpy(np.float32).clip(0)) / 10
        self.outcome = (1 + jobs.failed + 2 * jobs.cancelled).to_numpy(np.int64)  # 1 completed, 2 failed, 3 cancelled

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        for name, value in vars(self).items():
            np.save(folder / f"{name}.npy", value)

    @classmethod
    def open(cls, folder):
        out = cls.__new__(cls)
        for path in Path(folder).glob("*.npy"):
            setattr(out, path.stem, np.load(path, mmap_mode="r"))
        return out

    @property
    def split(self):
        return self.train, self.val, self.test

    def table(self, rows):
        return pd.DataFrame(self.x[rows], columns=self.columns)

    def dense(self, rows):
        return np.nan_to_num(self.x[rows], nan=0.)

    def sequence(self, rows):
        """Past jobs as [size, run time, time since it ended, same size as the new job] + outcome token."""
        past = self.history[rows]
        mask, i = past >= 0, past.clip(0)
        since = np.log1p((self.submit[rows][:, None] - self.end[i]).clip(0)) / 10
        values = np.stack([self.log_gpus[i], self.log_time[i], since, self.gpus[i] == self.gpus[rows][:, None]], -1)
        return (values * mask[..., None]).astype(np.float32), self.outcome[i] * mask, mask

    def with_history(self, rows, recent=5):
        """Tabular features plus the information the sequence model reads: last 5 jobs in full, means over all 20."""
        parts = []
        for chunk in np.array_split(rows, len(rows) // 100_000 + 1):
            values, tokens, mask = self.sequence(chunk)
            steps = np.concatenate([values, (tokens == 2)[..., None], (tokens == 3)[..., None]], -1).astype(np.float32)
            steps[~mask] = np.nan
            count = mask.sum(1)[:, None]
            mean = np.divide(np.nansum(steps, 1), count, out=np.full((len(chunk), steps.shape[2]), np.nan, np.float32),
                             where=count > 0)
            parts.append(np.hstack([steps[:, -recent:].reshape(len(chunk), -1), mean]))
        past = pd.DataFrame(np.vstack(parts)).add_prefix("past_")
        return pd.concat([self.table(rows), past], axis=1)


def prepare(folder, acme, helios, names=CLUSTERS):
    out = {}
    for name in names:
        path = Path(folder) / name
        if not (path / "x.npy").exists():
            Cluster(load(name, acme, helios)).save(path)
        out[name] = Cluster.open(path)
    return out


def training_sets():
    """(name, training clusters, clusters to predict)."""
    return ([(f"own-{c}", [c], [c]) for c in CLUSTERS] + [("pooled", list(CLUSTERS), list(CLUSTERS))]
            + [(f"others-{c}", [o for o in CLUSTERS if o != c], [c]) for c in CLUSTERS])


def fit_logistic(data, members):
    x = [data[c].dense(data[c].split[0]) for c in members]
    mean, std = moments(x)
    scale = lambda v: ((v - mean) / std).clip(-8, 8)
    model = LogisticRegression(max_iter=1000).fit(
        scale(np.concatenate(x)), np.concatenate([data[c].y[data[c].split[0]] for c in members]))
    return lambda c, rows: model.predict_proba(scale(data[c].dense(rows)))[:, 1]


def fit_trees(data, members, seed, model_name, threads):
    cost = model_name == "cost"
    inputs = lambda c, rows: data[c].with_history(rows) if model_name == "lgbm_history" else data[c].table(rows)
    x = [pd.concat([inputs(c, data[c].split[k]) for c in members]) for k in (0, 1)]
    target = [np.concatenate([(data[c].lost if cost else data[c].y)[data[c].split[k]] for c in members]) for k in (0, 1)]
    model = (fit_cost if cost else fit_gbm)(x[0], target[0], x[1], target[1], seed, threads)
    return lambda c, rows: model(inputs(c, rows))


def fit_sequence(data, members, seed, steps=3000, batch=1024, every=250, hidden=24, patience=4, log=None):
    """Keep the checkpoint with the best mean validation AP over the training clusters; stop after
    `patience` checks without improvement. Test rows are never used."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mean, std = moments([data[c].dense(data[c].split[0]) for c in members])
    pool = np.concatenate([np.stack([np.full(len(data[c].split[0]), k), data[c].split[0]], 1)
                           for k, c in enumerate(members)])
    model = SequenceModel(hidden, channels=4, tokens=4, static=len(mean))

    def logits(c, rows):
        values, tokens, mask = data[c].sequence(rows)
        static = ((data[c].dense(rows) - mean) / std).clip(-8, 8).astype(np.float32)
        return model(*map(torch.from_numpy, (values, tokens, static, mask)))[0]

    def predict(c, rows):
        model.eval()
        with torch.no_grad():
            return torch.cat([logits(c, rows[i:i + 8192]).sigmoid() for i in range(0, len(rows), 8192)]).numpy()

    checks = {c: np.sort(rng.permutation(data[c].split[1])[:20000]) for c in members}
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    best, state, best_step = -1, None, 0
    for step in range(1, steps + 1):
        model.train()
        picked = pool[rng.integers(len(pool), size=batch)]
        parts = [(c, picked[picked[:, 0] == k, 1]) for k, c in enumerate(members)]
        parts = [(c, rows) for c, rows in parts if len(rows)]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            torch.cat([logits(c, rows) for c, rows in parts]),
            torch.from_numpy(np.concatenate([data[c].y[rows] for c, rows in parts]).astype(np.float32)))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step % every == 0:
            score = np.mean([average_precision_score(data[c].y[rows], predict(c, rows)) for c, rows in checks.items()])
            if log:
                log(step, score)
            if score > best:
                best, state, best_step = score, {k: v.clone() for k, v in model.state_dict().items()}, step
            elif step - best_step >= patience * every:
                break
    model.load_state_dict(state)
    return predict


def fit_all(folder, acme, helios, models, seeds, threads, only=""):
    torch.set_num_threads(threads)
    sets = [s for s in training_sets() if s[0].startswith(only)]
    data = prepare(folder, acme, helios, {c for _, members, targets in sets for c in members + targets})
    for model in models:
        for seed in ([0] if model == "logistic" else seeds):  # logistic regression has no randomness
            for name, members, targets in sets:
                path = Path(folder) / f"{model}-{name}-{seed}.npz"
                if path.exists():
                    continue
                predict = (fit_logistic(data, members) if model == "logistic" else
                           fit_sequence(data, members, seed) if model == "sequence" else
                           fit_trees(data, members, seed, model, threads))
                np.savez(path, **{c: predict(c, data[c].split[2]) for c in targets})
                print("fitted", path.stem, flush=True)


def ranked(y, p, day_weights):
    """AP and ROC-AUC for each row of day_weights (a weight per job), exact under ties."""
    order = np.argsort(-p, kind="stable")
    last = np.flatnonzero(np.append(np.diff(p[order]) != 0, True))
    out = []
    for w in day_weights:
        w = w[order]
        tp, n = np.cumsum(w * y[order])[last], np.cumsum(w)[last]
        gain, fp = np.diff(tp, prepend=0), n - tp
        negatives = np.diff(fp, prepend=0)
        ap = (gain * tp / np.maximum(n, 1)).sum() / tp[-1] if tp[-1] else np.nan
        auc = (negatives * (tp - gain / 2)).sum() / (tp[-1] * fp[-1]) if tp[-1] and fp[-1] else np.nan
        out.append((ap, auc))
    return np.array(out)


def day_draws(day, draws=300, seed=0):
    """First row = the real test set; the others resample whole days with replacement."""
    days, index = np.unique(day, return_inverse=True)
    counts = np.random.default_rng(seed).multinomial(len(days), np.full(len(days), 1 / len(days)), size=draws)
    return np.vstack([np.ones(len(days), int), counts]), index


def within_budget(ordered_hours, rule):
    """Which jobs, in ranked order, fit in BUDGET of all GPU-hours?

    stop = end at the first job that does not fit; skip = pass over it and keep adding later jobs that fit.
    """
    spent = np.cumsum(ordered_hours)
    limit = BUDGET * spent[-1]
    if rule == "stop":
        return spent <= limit
    taken, used = np.zeros(len(spent), bool), 0.
    for i, h in enumerate(ordered_hours.tolist()):
        if used + h <= limit:
            taken[i], used = True, used + h
    return taken


def evaluate(p_seeds, y, hours, counts, index):
    """Metric -> array [1 + draws], averaged over seeds."""
    weights = [c[index] for c in counts]
    total, lost = (counts @ np.bincount(index, v, counts.shape[1]) for v in (hours, hours * y))
    runs = []
    for p in p_seeds:
        out = dict(zip(("average_precision", "roc_auc"), ranked(y, p, weights).T))
        order = np.argsort(-p, kind="stable")
        for share in TOP:
            flag = np.zeros(len(p))
            flag[order[:max(1, int(len(p) * share))]] = 1
            tag = f"top{round(share * 100)}pct"
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"failed_gpu_hours_{tag}"] = counts @ np.bincount(index, hours * y * flag, counts.shape[1]) / lost
                out[f"all_gpu_hours_{tag}"] = counts @ np.bincount(index, hours * flag, counts.shape[1]) / total
        # Equal budget: walk down the ranking until BUDGET of all GPU-hours is flagged (chance = BUDGET).
        spent = np.cumsum(hours[order])
        part = np.zeros(len(p))
        part[order] = ((BUDGET * spent[-1] - spent + hours[order]) / np.maximum(hours[order], 1e-12)).clip(0, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["failed_gpu_hours_equal_budget"] = counts @ np.bincount(index, hours * y * part, counts.shape[1]) / lost
            for rule in ("stop", "skip"):
                flag = np.zeros(len(p))
                flag[order[within_budget(hours[order], rule)]] = 1
                out[f"failed_gpu_hours_budget_{rule}"] = counts @ np.bincount(index, hours * y * flag, counts.shape[1]) / lost
                out[f"all_gpu_hours_budget_{rule}"] = counts @ np.bincount(index, hours * flag, counts.shape[1]) / total
        out["jobs_flagged_equal_budget"] = (counts @ np.bincount(index, part, counts.shape[1])
                                            / (counts @ np.bincount(index, minlength=counts.shape[1])))
        runs.append(out)
    return {k: np.mean([r[k] for r in runs], axis=0) for k in runs[0]}


def summary(draws):
    interval = lambda v: [float(x) for x in np.nanpercentile(v[1:], [2.5, 97.5])]
    return {k: dict(value=float(v[0]), interval=interval(v)) if np.isfinite(v).any() else None for k, v in draws.items()}


def predictions(folder, data, cluster):
    """name -> list of per-seed test scores."""
    folder, out = Path(folder), {}
    c, test = data[cluster], data[cluster].split[2]
    base = c.y[c.split[0]].mean()
    out["user failure rate"] = [c.table(test).fail_last20.astype(float).fillna(base).to_numpy()]
    out["most GPUs first"] = [c.table(test).log_gpus.to_numpy()]
    gpus = c.gpus[test]
    for training in TRAINING:
        name = "pooled" if training == "pooled" else f"{training}-{cluster}"
        for model in MODELS:
            runs = [np.load(f)[cluster] for f in sorted(folder.glob(f"{model}-{name}-*.npz"))]
            if runs:
                out[f"{model}, {training}"] = runs
        if f"lgbm, {training}" in out:
            out[f"lgbm x GPUs, {training}"] = [p * gpus for p in out[f"lgbm, {training}"]]
    return out


def burst_check(c, scores):
    """How much of a cluster's score rests on its busiest user or its worst day?"""
    test = c.split[2]
    y, user, day = c.y[test], c.user[test], c.day[test]
    top = pd.Series(user).value_counts().index[0]
    worst = pd.Series(y).groupby(day).sum().idxmax()
    subsets = {"all test jobs": np.ones(len(y), bool), "without busiest user": user != top,
               "without the day with most failures": day != worst,
               "without that day and the day before": ~np.isin(day, [worst - 1, worst]),
               "without both user and those days": (user != top) & ~np.isin(day, [worst - 1, worst])}
    fields = pd.DataFrame(dict(user=user, submit=c.submit[test], gpus=c.gpus[test], duration=c.duration[test], failed=y))
    metric = lambda p, m: dict(zip(("average_precision", "roc_auc"), map(float, ranked(y[m], p[m], [np.ones(m.sum())])[0])))
    return dict(
        test_jobs=len(y), test_failures=int(y.sum()), busiest_user_job_share=float((user == top).mean()),
        busiest_user_failure_share=float(y[user == top].sum() / y.sum()),
        worst_day_failure_share=float(y[day == worst].sum() / y.sum()), worst_day_jobs=int((day == worst).sum()),
        worst_day_failure_rate=float(y[day == worst].mean()),
        worst_day_failures_from_busiest_user=float((user[(day == worst) & (y == 1)] == top).mean()),
        near_identical_jobs_share=float(fields.duplicated(keep=False).mean()),
        subsets={name: dict(jobs=int(m.sum()), failure_rate=float(y[m].mean()),
                            **{k: metric(np.mean(p, 0), m) for k, p in scores.items()
                               if k in ("user failure rate", "logistic, own", "lgbm, own", "lgbm, others")})
                 for name, m in subsets.items() if m.any()})


PAIRS = [("lgbm, pooled", "lgbm, own"), ("lgbm, others", "lgbm, own"), ("lgbm, own", "logistic, own"),
         ("lgbm, own", "user failure rate"), ("lgbm, others", "user failure rate")] + [
    (a, b) for t in TRAINING for a, b in ((f"sequence, {t}", f"lgbm, {t}"), (f"sequence, {t}", f"lgbm_history, {t}"),
                                          (f"lgbm_history, {t}", f"lgbm, {t}"))] + [
    (f"lgbm, {t}", f"cost, {t}") for t in TRAINING] + [
    (f"{m}, {t}", "most GPUs first") for m in ("cost", "lgbm x GPUs") for t in TRAINING]


def report_cluster(name, folder, acme, helios):
    data = prepare(folder, acme, helios, [name])
    c, test = data[name], data[name].split[2]
    y, hours, gpus, day = c.y[test], c.hours[test], c.gpus[test], c.day[test]
    counts, index = day_draws(day)
    lost, local = np.sort(c.lost[test])[::-1], lambda t: str(pd.Timestamp(t + 8 * 3600, unit="s"))
    dataset = dict(
        gpu_jobs=len(c.y), users=len(c.users), sizes=[len(s) for s in c.split], test_days=counts.shape[1],
        first=local(c.submit.min()), last=local(c.submit.max()),
        failure_rate=[float(c.y[s].mean()) for s in c.split], test_gpu_hours=float(hours.sum()),
        test_failed_gpu_hours=float(lost.sum()), costliest_1pct_of_failures_share=float(top_share(lost)),
        costliest_10_failures_share=float(lost[:10].sum() / lost.sum()))
    scores = predictions(folder, data, name)
    draws = {k: evaluate(p, y, hours, counts, index) for k, p in scores.items()}
    by_size = {}
    for size, (low, high) in SIZES.items():
        m = (gpus >= low) & (gpus <= high)
        by_size[size] = dict(jobs=int(m.sum()))
        if m.any():
            by_size[size].update(
                failure_rate=float(y[m].mean()), failed_gpu_hours_share=float((hours * y)[m].sum() / lost.sum()),
                models={k: summary(evaluate([p[m] for p in ps], y[m], hours[m], *day_draws(day[m])))
                        for k, ps in scores.items() if not k.startswith("logistic")})
    return dict(dataset=dataset, results={k: dict(summary(d), seeds=len(scores[k])) for k, d in draws.items()},
                by_size=by_size, burst_check=burst_check(c, scores),
                differences={f"{a} minus {b}": summary({m: draws[a][m] - draws[b][m] for m in draws[a]})
                             for a, b in PAIRS if a in draws and b in draws}), set(c.users.tolist())


def report(folder, acme, helios, workers=6):
    with ProcessPoolExecutor(workers) as pool:
        jobs = {c: pool.submit(report_cluster, c, folder, acme, helios) for c in CLUSTERS}
        parts = {c: j.result() for c, j in jobs.items()}
    return dict(seeds=list(SEEDS), clusters={c: part for c, (part, _) in parts.items()},
                shared_user_ids={f"{a}/{b}": len(parts[a][1] & parts[b][1])
                                 for i, a in enumerate(CLUSTERS) for b in CLUSTERS[i + 1:]})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--acme", default="data/AcmeTrace/data/job_trace")
    parser.add_argument("--helios", default="data/HeliosData/data")
    parser.add_argument("--cache", default="runs/clusters")
    parser.add_argument("--models", nargs="*", default=[], choices=MODELS)
    parser.add_argument("--only", default="", help="fit only training sets whose name starts with this, e.g. own")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--report", help="write the scored results to this JSON file")
    args = parser.parse_args()
    if args.models:
        fit_all(args.cache, args.acme, args.helios, args.models, args.seeds, args.threads, args.only)
    if args.report:
        Path(args.report).write_text(json.dumps(report(args.cache, args.acme, args.helios), indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
