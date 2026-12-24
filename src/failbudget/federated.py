"""Phase 3 (exploratory): transfer to a new organisation, federated training, one malicious cluster.

The plan, including what counts as success, is in docs/phase3-plan.md and was committed before any run.

  python -m failbudget.federated --run A B C                       # fits are cached in runs/phase3
  python -m failbudget.federated --report docs/phase3-results.json
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from .acme import fit_gbm, moments, network
from .clusters import (ACME, BUDGET, CLUSTERS, HELIOS, SEEDS, day_draws, fit_logistic, fit_trees, predictions, prepare,
                       ranked)

DAYS, MUS = (1, 3, 7, 14, 30), (.001, .01, .1)
ORGS = {"helios": HELIOS, "acme": ACME}
KINDS = {"logistic": .01, "mlp": .001}  # learning rates
ATTACKS, RULES = ("flip", "scaled", "costly"), ("mean", "median", "trimmed", "krum")


def aggregate(updates, rule, f=1):
    """updates: [clients, parameters]."""
    if rule == "mean":
        return updates.mean(0)
    if rule == "krum":
        n = len(updates)
        if n < 2 * f + 3:
            raise ValueError("Krum needs at least 2f + 3 clients")
        distance = torch.cdist(updates.double(), updates.double()) ** 2
        distance.fill_diagonal_(float("inf"))
        return updates[distance.sort(1).values[:, :n - f - 2].sum(1).argmin()]
    ordered = updates.sort(0).values
    if rule == "trimmed":
        return ordered[f:-f].mean(0)
    n = len(ordered)
    return (ordered[(n - 1) // 2] + ordered[n // 2]) / 2


def poison(y, lost, attack):
    """Labels a malicious client trains on."""
    y = y.copy()
    if attack in ("flip", "scaled"):
        return 1 - y
    failed = np.flatnonzero(y)
    y[failed[np.argsort(-lost[failed], kind="stable")[:max(1, len(failed) // 10)]]] = 0
    return y


def train(clients, kind, seed, mu=0., rule="mean", attacker=None, attack=None, validation=None, rounds=60, steps=50):
    """Federated training; one client = ordinary training. Returns the model and its best validation AP.

    With `validation` the best round is kept, otherwise the last. mu > 0 is FedProx.
    """
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    tensors = [(torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))) for x, y in clients]
    width = clients[0][0].shape[1]
    model = network(width) if kind == "mlp" else torch.nn.Linear(width, 1)
    current, best, kept = parameters_to_vector(model.parameters()).detach().clone(), -1, None
    for _ in range(rounds):
        updates = []
        for k, (x, y) in enumerate(tensors):
            vector_to_parameters(current.clone(), model.parameters())
            anchors = [p.detach().clone() for p in model.parameters()]
            optimizer = torch.optim.Adam(model.parameters(), lr=KINDS[kind], weight_decay=1e-5)
            for _ in range(steps):
                i = torch.randint(len(x), (512,), generator=generator)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x[i]).squeeze(-1), y[i])
                if mu:
                    loss = loss + mu / 2 * sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchors))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            new = parameters_to_vector(model.parameters()).detach().clone()
            if k == attacker and attack == "scaled":
                new = current + len(tensors) * (new - current)
            updates.append(new)
        current = aggregate(torch.stack(updates), rule)
        if validation:
            vector_to_parameters(current.clone(), model.parameters())
            score = np.mean([average_precision_score(y, output(model, x)) for x, y in validation])
            if score > best:
                best, kept = score, current.clone()
    vector_to_parameters((current if kept is None else kept).clone(), model.parameters())
    return model, best


def output(model, x):
    with torch.no_grad():
        return model(torch.from_numpy(x)).squeeze(-1).numpy()


def fit_network(data, members, kind, seed, pooled=False, select=True, attacker=None, attack=None, **options):
    center = moments([data[c].dense(data[c].train) for c in members])
    scale = lambda c, rows: ((data[c].dense(rows) - center[0]) / center[1]).clip(-8, 8).astype(np.float32)
    clients = [(scale(c, data[c].train), np.array(data[c].y[data[c].train])) for c in members]
    if attack:
        k = members.index(attacker)
        clients[k] = clients[k][0], poison(clients[k][1], np.array(data[attacker].lost[data[attacker].train]), attack)
    if pooled:
        clients = [tuple(np.concatenate(v) for v in zip(*clients))]
    validation = [(scale(c, data[c].val), np.array(data[c].y[data[c].val])) for c in members] if select else None
    model, best = train(clients, kind, seed, validation=validation, attack=attack,
                        attacker=members.index(attacker) if attack else None, **options)
    return lambda c, rows: output(model, scale(c, rows)), best


def first_days(c, days, clock="days"):
    """Jobs submitted and finished in the first `days` days: (all, fitting part, last 20% for early stopping).
    The clock starts at the first finished job ("days") or, as first planned, the first submitted one ("days0").
    Helios begins with a few long jobs from before regular logging, so "days0" can hold no finished job."""
    cut = (c.end if clock == "days" else c.submit).min() + days * 86400
    if cut > c.submit[c.test].min():
        raise ValueError("Window reaches the test period")
    rows = np.flatnonzero((c.submit < cut) & (c.end < cut))
    if not len(rows):
        return rows, rows, rows
    edge = c.submit[rows[int(len(rows) * .8)]]
    return rows, rows[(c.submit[rows] < edge) & (c.end[rows] < edge)], rows[c.submit[rows] >= edge]


def fit_days(c, model, days, seed, clock="days"):
    rows, fit, stop = first_days(c, days, clock)
    if len(np.unique(c.y[rows])) < 2:
        return lambda x: np.zeros(len(x))
    if model == "logistic":
        x = c.dense(rows)
        mean, std = moments([x])
        scale = lambda v: ((v - mean) / std).clip(-8, 8)
        fitted = LogisticRegression(max_iter=1000).fit(scale(x), c.y[rows])
        return lambda t: fitted.predict_proba(scale(c.dense(t)))[:, 1]
    if min(len(np.unique(c.y[fit])), len(np.unique(c.y[stop]))) == 2:
        predict = fit_gbm(c.table(fit), c.y[fit], c.table(stop), c.y[stop], seed, 1)
        return lambda t: predict(c.table(t))
    import lightgbm as lgb
    fitted = lgb.LGBMClassifier(n_estimators=100, learning_rate=.03, num_leaves=31, subsample=.8, subsample_freq=1,
                                random_state=seed, n_jobs=1, verbose=-1).fit(c.table(rows), c.y[rows])
    return lambda t: fitted.predict_proba(c.table(t))[:, 1]


def score(c, p, name):
    """AP and cost at 25% for the real test set (first) and 300 day resamples. Same draws for every model."""
    test = c.test
    y, hours = np.array(c.y[test]), np.array(c.hours[test])
    counts, index = day_draws(np.array(c.day[test]), seed=CLUSTERS.index(name))
    order = np.argsort(-p, kind="stable")
    spent, part = np.cumsum(hours[order]), np.zeros(len(p))
    part[order] = ((BUDGET * spent[-1] - spent + hours[order]) / np.maximum(hours[order], 1e-12)).clip(0, 1)
    by_day = lambda v: counts @ np.bincount(index, v, counts.shape[1])
    with np.errstate(invalid="ignore", divide="ignore"):
        cost = by_day(hours * y * part) / by_day(hours * y)
    return np.stack([ranked(y, p, [w[index] for w in counts])[:, 0], cost])


def tasks(parts, mu):
    out = []
    if "A" in parts:
        for model in ("lgbm", "logistic"):
            for seed in SEEDS if model == "lgbm" else (0,):
                out += [("transfer", model, org, seed) for org in ORGS]
                out += [(clock, model, c, d, seed) for clock in ("days", "days0") for c in CLUSTERS for d in DAYS]
    if "mu" in parts:
        out += [("mu", kind, m) for kind in KINDS for m in MUS]
    if "B" in parts:
        for kind in KINDS:
            for seed in SEEDS:
                out += [("net", kind, "local", c, 0., seed) for c in CLUSTERS]
                for group in ("all", *ORGS):
                    out += [("net", kind, "pooled", group, 0., seed), ("net", kind, "fedavg", group, 0., seed),
                            ("net", kind, "fedprox", group, mu[kind], seed)]
    if "C" in parts:
        for kind in KINDS:
            for seed in SEEDS:
                for rule in RULES:
                    out += [("attack", kind, rule, "none", "none", seed)]
                    out += [("attack", kind, rule, a, c, seed) for a in ATTACKS for c in CLUSTERS]
    return out


def run(task, folder, cache):
    path = Path(folder) / ("-".join(map(str, task)) + ".npz")
    if path.exists():
        return path.stem
    torch.set_num_threads(1)
    data, extra = prepare(cache, None, None), {}
    if task[0] == "transfer":
        _, model, org, seed = task
        members, targets = list(ORGS[org]), [c for c in CLUSTERS if c not in ORGS[org]]
        predict = fit_logistic(data, members) if model == "logistic" else fit_trees(data, members, seed, "lgbm", 2)
    elif task[0] in ("days", "days0"):
        clock, model, c, days, seed = task
        fitted, targets = fit_days(data[c], model, days, seed, clock), [c]
        predict, extra = (lambda name, rows: fitted(rows)), dict(jobs=len(first_days(data[c], days, clock)[0]))
    elif task[0] == "mu":
        _, extra["validation"] = fit_network(data, list(CLUSTERS), task[1], 0, mu=task[2])
        targets = []
    elif task[0] == "net":
        _, kind, method, group, mu, seed = task
        members = [group] if group in CLUSTERS else list(CLUSTERS if group == "all" else ORGS[group])
        targets = [group] if group in CLUSTERS else [c for c in CLUSTERS if group == "all" or c not in members]
        predict, extra["validation"] = fit_network(data, members, kind, seed, pooled=method == "pooled", mu=mu)
    else:
        _, kind, rule, attack, attacker, seed = task
        predict, _ = fit_network(data, list(CLUSTERS), kind, seed, select=False, rule=rule,
                                 **({} if attack == "none" else dict(attack=attack, attacker=attacker)))
        targets = [c for c in CLUSTERS if c != attacker]
    np.savez(path, **{c: score(data[c], predict(c, data[c].test), c) for c in targets}, **extra)
    return path.stem


def load(folder, *task):
    """Scores averaged over seeds: {cluster: [2, 1 + draws]}."""
    runs = [np.load(f) for f in sorted(Path(folder).glob("-".join(map(str, task)) + "-[0-9].npz"))]
    if not runs:
        raise FileNotFoundError(task)
    return {k: np.mean([r[k] for r in runs], 0) for k in runs[0].files if k in CLUSTERS}


def show(v):
    """v: [2, 1 + draws] -> value and 95% interval for AP and cost at 25%."""
    return {name: dict(value=float(x[0]), interval=[float(q) for q in np.nanpercentile(x[1:], [2.5, 97.5])])
            for name, x in zip(("average_precision", "cost_at_25pct"), v)}


def average(scores, clusters):
    """Mean over clusters; Kalos never enters the cost average."""
    keep = [c for c in clusters if c != "kalos"]
    return np.stack([np.mean([scores[c][0] for c in clusters], 0), np.mean([scores[c][1] for c in keep], 0)])


def earth_check(folder, c):
    """Why Earth's LightGBM curve falls between 14 and 30 days: what the window holds, and the mean AP of the
    day resamples with and without the test day that has the most failures. Uses saved scores only."""
    day = np.array(c.day[c.test])
    counts, index = day_draws(day, seed=CLUSTERS.index("earth"))
    burst = counts[1:, np.bincount(index, c.y[c.test]).argmax()] > 0  # row 0 is the real test set, not a draw
    out = dict(resamples_with_burst_day=int(burst.sum()), resamples_without=int((~burst).sum()), windows={})
    for d in (14, 30):
        rows = first_days(c, d)[0]
        draws = load(folder, "days", "lgbm", "earth", d)["earth"][0][1:]
        seeds = [float(np.load(f)["earth"][0][0]) for f in sorted(Path(folder).glob(f"days-lgbm-earth-{d}-[0-9].npz"))]
        out["windows"][d] = dict(jobs=len(rows), failure_rate=float(np.mean(c.y[rows])), ap_by_seed=seeds,
                                 busiest_user_share=float(np.unique(c.user[rows], return_counts=True)[1].max() / len(rows)),
                                 ap_with_burst_day=float(np.nanmean(draws[burst])), ap_without_burst_day=float(np.nanmean(draws[~burst])))
    return out


def report(folder, cache):
    data = prepare(cache, None, None)
    base = {}
    for c in CLUSTERS:
        old = predictions(cache, {c: data[c]}, c)
        base[c] = {k: np.mean([score(data[c], p, c) for p in old[k]], 0) for k in
                   ("user failure rate", "lgbm, own", "lgbm, pooled", "logistic, own")}
    out = dict(transfer={}, federated={}, malicious={},
               mu=json.loads((Path(folder) / "mu.json").read_text(encoding="utf-8")))
    transfer = {(m, o): load(folder, "transfer", m, o) for m in ("lgbm", "logistic") for o in ORGS}
    for c in CLUSTERS:
        org = "acme" if c in HELIOS else "helios"
        out["transfer"][c] = dict(trained_on=org, later_data_predicts_earlier=org == "acme",
                                  user_failure_rate=show(base[c]["user failure rate"]), models={})
        for m in ("lgbm", "logistic"):
            moved, own = transfer[m, org][c], base[c][f"{m}, own"]
            curves = {}
            for clock in ("days", "days0"):
                curve = {d: load(folder, clock, m, c, d)[c] for d in DAYS}
                near = [curve[d][0][0] >= moved[0][0] - .01 for d in DAYS]
                match = [d for i, d in enumerate(DAYS) if all(near[i:])]
                jobs = {d: int(np.load(Path(folder) / f"{clock}-{m}-{c}-{d}-0.npz")["jobs"]) for d in DAYS}
                curves[clock] = dict(days_to_match=match[0] if match else None, windows={
                    d: dict(jobs=jobs[d], score=show(curve[d]), minus_transferred=show(curve[d] - moved)) for d in DAYS})
            out["transfer"][c]["models"][m] = dict(
                transferred=show(moved), own=show(own), transferred_minus_rule=show(moved - base[c]["user failure rate"]),
                transferred_minus_own=show(moved - own),
                own_full_matches=bool(own[0][0] >= moved[0][0] - .01),
                curve=curves["days"], curve_as_planned=curves["days0"])
    out["earth_check"] = earth_check(folder, data["earth"])
    out["transfer_mean"] = {}
    for m in ("lgbm", "logistic"):
        moved = {c: transfer[m, "acme" if c in HELIOS else "helios"][c] for c in CLUSTERS}
        mean = {k: average({c: base[c][k] for c in CLUSTERS}, CLUSTERS) for k in ("user failure rate", f"{m}, own")}
        here = average(moved, CLUSTERS)
        out["transfer_mean"][m] = dict(transferred=show(here), minus_rule=show(here - mean["user failure rate"]),
                                       minus_own=show(here - mean[f"{m}, own"]))
    mu = out["mu"]["chosen"]
    for kind in KINDS:
        local = {c: load(folder, "net", kind, "local", c, 0.)[c] for c in CLUSTERS}
        entry = out["federated"][kind] = {}
        for group in ("all", *ORGS):
            fits = {m: load(folder, "net", kind, m, group, mu[kind] if m == "fedprox" else 0.) for m in ("pooled", "fedavg", "fedprox")}
            fits["local"] = local
            targets = [c for c in CLUSTERS if group == "all" or c not in ORGS[group]]
            fits["lgbm"] = {c: base[c]["lgbm, pooled"] if group == "all" else transfer["lgbm", group][c] for c in targets}
            fits["user failure rate"] = {c: base[c]["user failure rate"] for c in targets}
            pairs = [("fedavg", "local"), ("fedavg", "pooled"), ("fedprox", "fedavg"), ("fedavg", "lgbm"), ("fedavg", "user failure rate")]
            block = lambda pick: dict(methods={m: show(pick(s)) for m, s in fits.items()},
                                      differences={f"{a} minus {b}": show(pick(fits[a]) - pick(fits[b])) for a, b in pairs})
            entry[group] = dict(clusters={c: block(lambda s: s[c]) for c in targets}, mean=block(lambda s: average(s, targets)))
    for kind in KINDS:
        clean = {r: load(folder, "attack", kind, r, "none", "none") for r in RULES}
        honest = {a: [c for c in CLUSTERS if c != a] for a in CLUSTERS}
        over = lambda f: np.mean([f(a) for a in CLUSTERS], 0)  # every cluster takes a turn as attacker
        plain = over(lambda a: average(clean["mean"], honest[a]))
        entry = out["malicious"][kind] = dict(no_attack={}, attacks={})
        for r in RULES:
            v = over(lambda a: average(clean[r], honest[a]))
            entry["no_attack"][r] = dict(score=show(v), minus_plain_mean=show(v - plain))
        for attack in ATTACKS:
            entry["attacks"][attack] = {}
            for r in RULES:
                hit = {a: load(folder, "attack", kind, r, attack, a) for a in CLUSTERS}
                change = lambda a: average(hit[a], honest[a]) - average(clean["mean"], honest[a])
                each = {a: show(change(a)) for a in CLUSTERS}
                entry["attacks"][attack][r] = dict(score=show(over(lambda a: average(hit[a], honest[a]))),
                                                   minus_plain_mean_without_attack=show(over(change)), by_attacker=each)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", nargs="*", default=[], choices=["A", "B", "C"])
    parser.add_argument("--folder", default="runs/phase3")
    parser.add_argument("--cache", default="runs/clusters", help="arrays and fits written by failbudget.clusters")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--report", help="write the scored results to this JSON file")
    args = parser.parse_args()
    folder = Path(args.folder)
    folder.mkdir(parents=True, exist_ok=True)

    def go(todo):
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(run, t, args.folder, args.cache) for t in todo]
            for n, job in enumerate(as_completed(jobs), 1):
                print(f"{n}/{len(jobs)} {job.result()}", flush=True)

    mu = None
    if "B" in args.run:
        go(tasks(["mu"], None))
        found = {k: {m: float(np.load(folder / f"mu-{k}-{m}.npz")["validation"]) for m in MUS} for k in KINDS}
        mu = {k: max(v, key=v.get) for k, v in found.items()}
        (folder / "mu.json").write_text(json.dumps(dict(validation_ap=found, chosen=mu)), encoding="utf-8")
    if args.run:
        go(tasks(args.run, mu))
    if args.report:
        Path(args.report).write_text(json.dumps(report(args.folder, args.cache), indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
