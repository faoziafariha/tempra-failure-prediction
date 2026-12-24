"""Real-data benchmark: predict, at submission time, whether a GPU job will fail.

Data: AcmeTrace (Shanghai AI Lab, NSDI'24, CC BY 4.0), clusters Seren and Kalos, Mar-Aug 2023.
Every feature uses only what the scheduler knew when the job was submitted.
"""
import argparse
import copy
import heapq
import json
from collections import defaultdict, deque
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

CLUSTERS = ("seren", "kalos")
FAILED = {"FAILED", "NODE_FAIL", "TIMEOUT"}  # same grouping as the trace authors
TYPES = ["Eval", "SFT", "MLLM", "Debug", "Pretrain", "Other"]
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def load_jobs(folder, cluster):
    jobs = pd.read_csv(Path(folder) / f"trace_{cluster}.csv", low_memory=False)
    jobs = jobs[(jobs.gpu_num > 0) & (jobs.state != "RUNNING")].copy()
    for name in ("submit", "end"):
        times = pd.to_datetime(jobs[f"{name}_time"], utc=True)
        jobs[f"{name}_s"] = (times - EPOCH).dt.total_seconds()
    jobs = jobs.dropna(subset=["submit_s", "end_s"])
    jobs["failed"] = jobs.state.isin(FAILED).astype(int)
    return jobs.sort_values("submit_s", kind="stable").reset_index(drop=True)


def features(jobs):
    """A past job enters a history feature only if it ENDED strictly before this submission."""
    running, past = [], defaultdict(lambda: deque(maxlen=20))  # heap of (end, user, failed)
    everyone, same_shape = deque(maxlen=200), {}
    active, last_end, rows = defaultdict(int), {}, []
    columns = zip(jobs.submit_s, jobs.end_s, jobs.user, jobs.failed, jobs.gpu_num, jobs.type)
    for submit, end, user, failed, gpus, kind in columns:
        while running and running[0][0] < submit:
            t, u, shape, f = heapq.heappop(running)
            past[u].append(f)
            everyone.append(f)
            same_shape[u, shape] = f
            last_end[u] = t
            active[u] -= 1
        history = list(past[user])
        mean = lambda values: float(np.mean(values)) if values else np.nan
        shape = (gpus, kind)
        rows.append((mean(history[-1:]), mean(history[-5:]), mean(history), len(history),
                     same_shape.get((user, shape), np.nan), active[user], mean(everyone),
                     np.log1p(submit - last_end[user]) if user in last_end else np.nan))
        heapq.heappush(running, (end, user, shape, failed))
        active[user] += 1
    x = pd.DataFrame(rows, columns=["fail_last1", "fail_last5", "fail_last20", "history_len",
                                    "fail_same_shape", "active_jobs", "cluster_fail_200",
                                    "log_since_last_end"])
    x["log_gpus"], x["log_nodes"] = np.log1p(jobs.gpu_num), np.log1p(jobs.node_num)
    x["cpus_per_gpu"] = jobs.cpu_num / jobs.gpu_num
    hour = jobs.submit_s % 86400 / 86400 * 2 * np.pi
    x["hour_sin"], x["hour_cos"] = np.sin(hour), np.cos(hour)
    for kind in TYPES:
        x[f"type_{kind}"] = (jobs.type == kind).astype(float)
    return x.astype(np.float32)


def chronological(jobs):
    """60/20/20 by submission; drop jobs whose outcome was unknown when the next split began."""
    a, b = np.quantile(jobs.submit_s, [.6, .8])
    train = (jobs.submit_s < a) & (jobs.end_s < a)
    val = (jobs.submit_s >= a) & (jobs.submit_s < b) & (jobs.end_s < b)
    return [np.flatnonzero(m) for m in (train, val, jobs.submit_s >= b)]


def fit_gbm(xt, yt, xv, yv, seed, threads=2):
    model = lgb.LGBMClassifier(n_estimators=1000, learning_rate=.03, num_leaves=31, subsample=.8,
                               subsample_freq=1, random_state=seed, n_jobs=threads, verbose=-1)
    model.fit(xt, yt, eval_set=[(xv, yv)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(50, verbose=False)])
    return lambda x: model.predict_proba(x)[:, 1]


def fit_cost(xt, hours, xv, hours_v, seed, threads=2):
    """Regress GPU-hours lost to failure directly (0 for jobs that do not fail)."""
    model = lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.5, n_estimators=1000,
                              learning_rate=.03, random_state=seed, n_jobs=threads, verbose=-1)
    model.fit(xt, hours, eval_set=[(xv, hours_v)], callbacks=[lgb.early_stopping(50, verbose=False)])
    return model.predict


def dense(x, center=None):
    """Zero-fill missing history (missingness is visible through history_len) for linear/NN models."""
    x = x.fillna(0).to_numpy(np.float32)
    return x if center is None else ((x - center[0]) / center[1]).clip(-8, 8).astype(np.float32)


def moments(parts):
    """Global mean/std from per-client count, sum and sum of squares: no rows leave a client."""
    n = sum(len(p) for p in parts)
    mean = sum(p.sum(0, dtype=np.float64) for p in parts) / n
    second = sum((p.astype(np.float64) ** 2).sum(0) for p in parts) / n
    return mean, np.sqrt(np.maximum(second - mean ** 2, 0)) + 1e-6


def network(width):
    return torch.nn.Sequential(torch.nn.Linear(width, 64), torch.nn.ReLU(),
                               torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))


def local_epoch(model, x, y, steps, generator):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    for _ in range(steps):
        idx = torch.randint(len(x), (512,), generator=generator)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x[idx]).squeeze(-1), y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.state_dict()


def fedavg(clients, validation, seed, rounds=60, steps=50):
    """Equal-weight FedAvg. One client = ordinary local training. Best round by mean client val AP."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    tensors = [(torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))) for x, y in clients]
    model = network(clients[0][0].shape[1])
    predict = lambda m, x: torch.sigmoid(m(torch.from_numpy(x))).detach().numpy()[:, 0]
    best, best_state = -1, None
    for _ in range(rounds):
        states = [local_epoch(copy.deepcopy(model), x, y, steps, generator) for x, y in tensors]
        model.load_state_dict({k: sum(s[k] for s in states) / len(states) for k in states[0]})
        score = np.mean([average_precision_score(y, predict(model, x)) for x, y in validation])
        if score > best:
            best, best_state = score, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return lambda x: predict(model, x)


def day_interval(y, p, day, seed=0, draws=300):
    """95% interval for AP, resampling whole days because jobs arrive in correlated bursts."""
    rng, groups = np.random.default_rng(seed), [np.flatnonzero(day == d) for d in np.unique(day)]
    scores = []
    for _ in range(draws):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if 0 < y[idx].sum() < len(idx):
            scores.append(average_precision_score(y[idx], p[idx]))
    return np.percentile(scores, [2.5, 97.5]).tolist()


def score(jobs, idx, p):
    y, hours = jobs.failed.to_numpy()[idx], jobs.gpu_time.to_numpy()[idx] / 3600
    flagged = np.zeros(len(p), bool)
    flagged[np.argsort(-p, kind="stable")[:len(p) // 10]] = True
    lost = hours * y
    return dict(average_precision=float(average_precision_score(y, p)), roc_auc=float(roc_auc_score(y, p)),
                ap_interval=day_interval(y, p, (jobs.submit_s.to_numpy()[idx] // 86400)),
                precision_top10pct=float(y[flagged].mean()), recall_top10pct=float(y[flagged].sum() / y.sum()),
                failed_gpu_hours_top10pct=float(lost[flagged].sum() / lost.sum()),
                all_gpu_hours_top10pct=float(hours[flagged].sum() / hours.sum()))


def top_share(lost):
    """Share of failed GPU-hours held by the costliest 1% of failed jobs."""
    costs = np.sort(lost[lost > 0])[::-1]
    return costs[:max(1, len(costs) // 100)].sum() / costs.sum()


def run(folder, seeds=(0, 1, 2)):
    data = {}
    for c in CLUSTERS:
        jobs = load_jobs(folder, c)
        data[c] = (jobs, features(jobs), jobs.failed.to_numpy(), chronological(jobs))
    part = lambda c, k: (data[c][1].iloc[data[c][3][k]], data[c][2][data[c][3][k]])
    stack = lambda k: (pd.concat([part(c, k)[0] for c in CLUSTERS]), np.concatenate([part(c, k)[1] for c in CLUSTERS]))
    lost = lambda c, k: (data[c][0].failed * data[c][0].gpu_time / 3600).to_numpy()[data[c][3][k]]
    report = {"dataset": {}, "results": {}}
    for c in CLUSTERS:
        jobs, _, y, splits = data[c]
        report["dataset"][c] = dict(
            gpu_jobs=len(jobs), first=str(jobs.submit_time.min()), last=str(jobs.submit_time.max()),
            sizes=[len(s) for s in splits], failure_rate=[float(y[s].mean()) for s in splits],
            costliest_1pct_of_failures_share=float(top_share(lost(c, 2))),
            test_failed_gpu_hours=float((jobs.gpu_time.to_numpy()[splits[2]] * y[splits[2]]).sum() / 3600))
    models = defaultdict(list)
    for seed in seeds:
        for c in CLUSTERS:
            models[f"LightGBM, trained on {c}"].append((fit_gbm(*part(c, 0), *part(c, 1), seed), None))
        models["LightGBM, pooled"].append((fit_gbm(*stack(0), *stack(1), seed), None))
        models["LightGBM cost model, pooled"].append((fit_cost(
            stack(0)[0], np.concatenate([lost(c, 0) for c in CLUSTERS]),
            stack(1)[0], np.concatenate([lost(c, 1) for c in CLUSTERS]), seed), None))
        for name, members in [(f"MLP, trained on {c}", [c]) for c in CLUSTERS] + [("MLP, FedAvg", CLUSTERS)]:
            center = moments([dense(part(c, 0)[0]) for c in members])
            to = lambda k: [(dense(part(c, k)[0], center), part(c, k)[1]) for c in members]
            models[name].append((fedavg(to(0), to(1), seed), center))
        x, y = stack(0)
        center = moments([dense(x)])
        models["MLP, pooled"].append((fedavg([(dense(x, center), y)],
                                            [(dense(part(c, 1)[0], center), part(c, 1)[1]) for c in CLUSTERS], seed), center))
    x, y = stack(0)
    scaler = StandardScaler().fit(dense(x))
    logistic = LogisticRegression(max_iter=1000).fit(scaler.transform(dense(x)), y)
    for c in CLUSTERS:
        jobs, _, labels, splits = data[c]
        test, idx = part(c, 2)[0], splits[2]
        base = labels[splits[0]].mean()
        out = {"User's recent failure rate": score(jobs, idx, test.fail_last20.fillna(base).to_numpy()),
               "Largest GPU request first": score(jobs, idx, test.log_gpus.to_numpy()),
               "Logistic regression, pooled": score(jobs, idx, logistic.predict_proba(scaler.transform(dense(test)))[:, 1])}
        for name, fitted in models.items():
            runs = [score(jobs, idx, f(test if center is None else dense(test, center))) for f, center in fitted]
            out[name] = {k: np.mean([r[k] for r in runs], axis=0).tolist() for k in runs[0]}
            out[name]["ap_seed_sd"] = float(np.std([r["average_precision"] for r in runs], ddof=1)) if len(runs) > 1 else None
        report["results"][c] = out
    report["seeds"] = list(seeds)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="folder holding trace_seren.csv and trace_kalos.csv")
    parser.add_argument("--output", default="docs/acme-results.json")
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    report = run(args.data, range(args.seeds))
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    for cluster, results in report["results"].items():
        info = report["dataset"][cluster]
        print(f"\n{cluster}: sizes {info['sizes']}, failure rates {[round(v, 3) for v in info['failure_rate']]}")
        for name, r in results.items():
            print(f"  {name:32s} AP {r['average_precision']:.3f} [{r['ap_interval'][0]:.3f}, {r['ap_interval'][1]:.3f}]"
                  f"  AUC {r['roc_auc']:.3f}  P@10% {r['precision_top10pct']:.2f}  failed GPU-h {r['failed_gpu_hours_top10pct']:.2f}"
                  f" (all GPU-h {r['all_gpu_hours_top10pct']:.2f})")


if __name__ == "__main__":
    main()
