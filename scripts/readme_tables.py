"""Write every reported number from the results files: the tables between <!-- name --> and <!-- /name --> in
README.md, docs/more-results.md and docs/interview-guide.md, the figure, and the static page in web/."""
import html
import json
import re
from pathlib import Path

read = lambda f: json.loads(Path(f).read_text(encoding="utf-8"))
P3, CURVES = read("docs/phase3-results.json"), read("docs/budget-curves.json")
R = json.loads(Path("docs/cluster-results.json").read_text(encoding="utf-8"))["clusters"]
CHECK = json.loads(Path("docs/asi-state-check.json").read_text(encoding="utf-8"))
AUDIT = json.loads(Path("docs/asi-day0-audit.json").read_text(encoding="utf-8"))
name = lambda c: c.title() + ("*" if c == "kalos" else "")
pct = lambda m: "<1%" if 0 < m["value"] < .005 else f"{m['value']:.0%}"
span = lambda m: f"{m['value']:.0%} ({m['interval'][0]:.0%}-{m['interval'][1]:.0%})"
ap = lambda m: f"{m['value']:.3f}"
diff = lambda m: f"{m['value']:+.3f} ({m['interval'][0]:+.3f} to {m['interval'][1]:+.3f})"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "| --- |" + " ---: |" * (len(head) - 1)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


cost = ["user failure rate", "lgbm, own", "cost, own", "lgbm x GPUs, own"]
blocks = {
    "cost": table(["Cluster", "User's recent failure rate", "LightGBM", "Cost model", "LightGBM x GPUs", "Jobs LightGBM flags"],
                  [[name(c)] + [span(p["results"][m]["failed_gpu_hours_equal_budget"]) for m in cost]
                   + [pct(p["results"]["lgbm, own"]["jobs_flagged_equal_budget"])] for c, p in R.items()]),
    "top10": table(["Cluster", "LightGBM: caught / flagged", "Cost model: caught / flagged", "LightGBM x GPUs: caught / flagged"],
                   [[name(c)] + [f"{pct(p['results'][m]['failed_gpu_hours_top10pct'])} / {pct(p['results'][m]['all_gpu_hours_top10pct'])}"
                                 for m in cost[1:]] for c, p in R.items()]),
    "training": table(["Cluster", "User's rate", "Own data", "All six", "Other five", "Other five minus own (95% interval)"],
                      [[name(c)] + [ap(p["results"][m]["average_precision"]) for m in
                                    ("user failure rate", "lgbm, own", "lgbm, pooled", "lgbm, others")]
                       + [diff(p["differences"]["lgbm, others minus lgbm, own"]["average_precision"])] for c, p in R.items()]),
    "sequence": table(["Cluster", "Own data", "All six", "Other five"],
                    [[name(c)] + [diff(p["differences"][f"sequence, {t} minus lgbm_history, {t}"]["average_precision"])
                                  for t in ("own", "pooled", "others")] for c, p in R.items()]),
    "size": table(["Cluster", "1 GPU", "2-7 GPUs", "8+ GPUs", "8+ GPUs: share of failed GPU-hours"],
                  [[name(c)] + [ap(g["models"]["lgbm, own"]["average_precision"]) + f" ({g['failure_rate']:.3f})" if g["jobs"] else "no jobs"
                                for g in p["by_size"].values()] + [f"{p['by_size']['8+ GPUs']['failed_gpu_hours_share']:.0%}"]
                   for c, p in R.items()]),
    "data": table(["Cluster", "GPU jobs", "Users", "First job", "Last job", "Test jobs (days)", "Test failure rate", "Failed share of test GPU-hours", "Ten costliest failures"],
                  [[name(c), f"{d['gpu_jobs']:,}", str(d["users"]), d["first"][:10], d["last"][:10], f"{d['sizes'][2]:,} ({d['test_days']})",
                    f"{d['failure_rate'][2]:.0%}", f"{d['test_failed_gpu_hours'] / d['test_gpu_hours']:.0%}", f"{d['costliest_10_failures_share']:.0%}"]
                   for c, d in ((c, p["dataset"]) for c, p in R.items())]),
}
b = R["earth"]["burst_check"]
sub = lambda k: b["subsets"][k]["lgbm, own"]["roc_auc"]
blocks["earth"] = (
    f"LightGBM's ROC-AUC of {sub('all test jobs'):.3f} on Earth comes mostly from one burst. One user submitted "
    f"{b['busiest_user_job_share']:.0%} of the test jobs, and one day holds {b['worst_day_failure_share']:.0%} of the test failures "
    f"({b['worst_day_failures_from_busiest_user']:.0%} of them from that user). Without that user and that day and the day before, "
    f"it is {sub('without both user and those days'):.3f}. The user's recent failure rate alone scores "
    f"{b['subsets']['all test jobs']['user failure rate']['roc_auc']:.3f} on the full test set.")
blocks["rejected"] = (
    f"**Alibaba ASI GPU trace v2026.** The schema lists `Failed` and `Succeeded` pod states, but we found neither in the hours we read. "
    f"All {AUDIT['rows']:,} GPU-pod rows of day 0 are `Unknown`. One sampled hour from each of the {CHECK['days']} days "
    f"({CHECK['rows_covered']:,} rows) never contains `Failed`, judging by the minimum and maximum state stored in each file; {sum(v for k, v in CHECK['summary'].items() if 'Standby' in k)} of those days "
    f"also have `Standby`, which is a capacity status, not an outcome. {AUDIT['pods_vanished_without_terminal_state'] / AUDIT['pods']:.0%} of day-0 "
    f"pods disappear with no recorded reason, and guessing that they failed would invent labels.")

# Phase 3
AP, COST, HELIOS = "average_precision", "cost_at_25pct", ("earth", "saturn", "uranus", "venus")
mark = lambda c: name(c) + (" (later data)" if c in HELIOS else "")
cdiff = lambda m: f"{100 * m['value']:+.0f} ({100 * m['interval'][0]:+.0f} to {100 * m['interval'][1]:+.0f})"
above, below = lambda m: m["interval"][0] > 0, lambda m: m["interval"][1] < 0
days = lambda e: "more than 30" if e["days_to_match"] is None else str(e["days_to_match"])
T, F, M = P3["transfer"], P3["federated"], P3["malicious"]
kinds = {"logistic": "Logistic regression", "mlp": "MLP"}
attack_names = {"flip": "Label flipping", "scaled": "Scaled update", "costly": "Costly-failure flipping"}
rule_names = {"mean": "Plain mean (no defence)", "median": "Median", "trimmed": "Trimmed mean", "krum": "Krum"}

blocks["transfer"] = table(
    ["Test cluster", "User's rate", "Transferred", "Own model", "Transferred minus user's rate", "Transferred minus own"],
    [[mark(c), ap(t["user_failure_rate"][AP]), ap(e["transferred"][AP]), ap(e["own"][AP]), diff(e["transferred_minus_rule"][AP]),
      diff(e["transferred_minus_own"][AP])] for c, t in T.items() for e in [t["models"]["lgbm"]]])
blocks["transfer-cost"] = table(
    ["Test cluster", "User's rate", "Transferred", "Own model", "Transferred minus user's rate, points"],
    [[mark(c), pct(t["user_failure_rate"][COST]), pct(e["transferred"][COST]), pct(e["own"][COST]), cdiff(e["transferred_minus_rule"][COST])]
     for c, t in T.items() for e in [t["models"]["lgbm"]]])
blocks["days"] = table(
    ["Test cluster", "Transferred", "1 day", "3 days", "7 days", "14 days", "30 days", "Days to match", "Days to match, logistic"],
    [[mark(c), ap(e["transferred"][AP])] + [ap(w["score"][AP]) for w in e["curve"]["windows"].values()]
     + [days(e["curve"]), days(t["models"]["logistic"]["curve"])] for c, t in T.items() for e in [t["models"]["lgbm"]]])
blocks["days-cost"] = table(
    ["Test cluster", "User's rate", "Transferred", "1 day", "3 days", "7 days", "14 days", "30 days"],
    [[mark(c), pct(t["user_failure_rate"][COST]), pct(e["transferred"][COST])] + [pct(w["score"][COST]) for w in e["curve"]["windows"].values()]
     for c, t in T.items() for e in [t["models"]["lgbm"]]])
blocks["days-planned"] = table(
    ["Test cluster", "LightGBM", "Logistic regression", "Finished jobs in the first 1 / 3 / 7 / 14 / 30 days"],
    [[mark(c)] + [days(t["models"][m]["curve_as_planned"]) for m in ("lgbm", "logistic")]
     + [" / ".join(f"{w['jobs']:,}" for w in t["models"]["lgbm"]["curve_as_planned"]["windows"].values())] for c, t in T.items()])
blocks["transfer-mean"] = table(
    ["Model", "AP minus user's rate", "AP minus own model", "Cost at 25% minus user's rate, points", "Cost at 25% minus own model, points"],
    [[label, diff(P3["transfer_mean"][m]["minus_rule"][AP]), diff(P3["transfer_mean"][m]["minus_own"][AP]),
      cdiff(P3["transfer_mean"][m]["minus_rule"][COST]), cdiff(P3["transfer_mean"][m]["minus_own"][COST])]
     for m, label in (("lgbm", "LightGBM"), ("logistic", "Logistic regression"))])
blocks["transfer-logistic"] = table(
    ["Test cluster", "Transferred AP", "Own AP", "AP minus user's rate", "Cost at 25% minus user's rate, points"],
    [[mark(c), ap(e["transferred"][AP]), ap(e["own"][AP]), diff(e["transferred_minus_rule"][AP]), cdiff(e["transferred_minus_rule"][COST])]
     for c, t in T.items() for e in [t["models"]["logistic"]]])
methods = {"local": "Local", "pooled": "Pooled", "fedavg": "FedAvg", "fedprox": "FedProx", "lgbm": "LightGBM (pooled, not federated)", "user failure rate": "User's rate"}
groups = {"all": "All six clusters", "helios": "Helios to Acme", "acme": "Acme to Helios (2 clients, later data)"}
cell = lambda v: f"{ap(v[AP])} / {pct(v[COST])}"
blocks["federated"] = table(
    ["Training clusters", "Model"] + list(methods.values()),
    [[g, kinds[k]] + [cell(F[k][q]["mean"]["methods"][m]) for m in methods] for q, g in groups.items() for k in kinds])
blocks["federated-diff"] = table(
    ["Training clusters", "Model", "FedAvg minus local, AP", "FedAvg minus pooled, AP", "FedAvg minus local, cost points", "FedProx minus FedAvg, AP"],
    [[g, kinds[k], diff(d["fedavg minus local"][AP]), diff(d["fedavg minus pooled"][AP]), cdiff(d["fedavg minus local"][COST]),
      diff(d["fedprox minus fedavg"][AP])] for q, g in groups.items() for k in kinds for d in [F[k][q]["mean"]["differences"]]])
blocks["federated-clusters"] = table(
    ["Cluster", "Model", "Local", "Pooled", "FedAvg", "FedAvg minus local, AP", "FedAvg minus pooled, AP"],
    [[name(c), kinds[k]] + [ap(x["methods"][m][AP]) for m in ("local", "pooled", "fedavg")]
     + [diff(x["differences"][f"fedavg minus {m}"][AP]) for m in ("local", "pooled")]
     for k in kinds for c, x in F[k]["all"]["clusters"].items()])
blocks["attacks"] = table(
    ["Model", "Aggregation", "Nobody attacks"] + list(attack_names.values()),
    [[kinds[k], rule_names[q], diff(M[k]["no_attack"][q]["minus_plain_mean"][AP]) if q != "mean" else "0 (reference)"]
     + [diff(M[k]["attacks"][a][q]["minus_plain_mean_without_attack"][AP]) for a in attack_names] for k in kinds for q in rule_names])
blocks["attacks-cost"] = table(
    ["Model", "Aggregation", "Nobody attacks"] + list(attack_names.values()),
    [[kinds[k], rule_names[q], cdiff(M[k]["no_attack"][q]["minus_plain_mean"][COST]) if q != "mean" else "0 (reference)"]
     + [cdiff(M[k]["attacks"][a][q]["minus_plain_mean_without_attack"][COST]) for a in attack_names] for k in kinds for q in rule_names])
FIVE = [c for c in R if c != "kalos"]
part, stop, skip = (f"failed_gpu_hours_{k}" for k in ("equal_budget", "budget_stop", "budget_skip"))
blocks["rules"] = table(
    ["Cluster", "LightGBM: part / stop / skip", "Cost model: part / stop / skip"],
    [[name(c)] + [" / ".join(f"{R[c]['results'][m][k]['value']:.1%}" for k in (part, stop, skip)) for m in ("lgbm, own", "cost, own")] for c in R])


# Verdicts, using the criteria in docs/phase3-plan.md
def listed(cs):
    cs = [c.title() for c in cs]
    return "none" if not cs else cs[0] if len(cs) == 1 else ", ".join(cs[:-1]) + " and " + cs[-1]


def harm(m):
    return (m[AP]["value"] <= -.02 and below(m[AP])) or (m[COST]["value"] <= -.05 and below(m[COST]))


rows = []
for m, label in (("lgbm", "LightGBM"), ("logistic", "Logistic regression")):
    e = {c: t["models"][m] for c, t in T.items()}
    beats = [c for c in e if above(e[c]["transferred_minus_rule"][AP])]
    slow = [c for c in e if (e[c]["curve"]["days_to_match"] or 99) > 7]
    cheap = [c for c in e if c != "kalos" and above(e[c]["transferred_minus_rule"][COST])]
    rows += [[f"Transferred {label} (not federated) beats the user's rate on AP", f"{len(beats)} of 6: {listed(beats)}"],
             [f"... and the cluster needs more than 7 days to match it", f"{len(set(beats) & set(slow))} of 6: {listed([c for c in beats if c in slow])}"],
             [f"Transferred {label} (not federated) catches clearly more failed GPU-hours than the user's rate", f"{len(cheap)} of 5: {listed(cheap)}"]]
for k in kinds:
    x = F[k]["all"]["clusters"]
    near = [c for c in x if abs(x[c]["differences"]["fedavg minus pooled"][AP]["value"]) <= .01]
    up, down = ([c for c in x if f(x[c]["differences"]["fedavg minus local"][AP])] for f in (above, below))
    prox = [c for c in x if above(x[c]["differences"]["fedprox minus fedavg"][AP])]
    rows += [[f"FedAvg close to pooled, {kinds[k]}", f"{'yes' if len(near) >= 5 else 'no'}, {len(near)} of 6"],
             [f"FedAvg clearly better / worse than local on AP, {kinds[k]}", f"better: {listed(up)}; worse: {listed(down)}"],
             [f"FedProx helps, {kinds[k]}", f"{'yes' if len(prox) >= 4 else 'no'}, clearly better on {len(prox)} of 6"]]
for k in kinds:
    for a, label in attack_names.items():
        hit = M[k]["attacks"][a]
        bad = hit["mean"]["minus_plain_mean_without_attack"]
        works = [rule_names[q] for q in ("median", "trimmed", "krum") if harm(bad)
                 and all(hit[q]["minus_plain_mean_without_attack"][v]["value"] >= bad[v]["value"] / 2 for v in (AP, COST))
                 and M[k]["no_attack"][q]["minus_plain_mean"][AP]["value"] > -.01]
        rows.append([f"{label}, {kinds[k]}", f"harmful; defences that work: {', '.join(works) or 'none'}" if harm(bad) else "not harmful by our threshold"])
blocks["verdicts"] = table(["Question", "Result"], rows).replace("| --- | ---: |", "| --- | --- |")

at = lambda b, m, i: f"{CURVES['mean_without_kalos'][b][m][i]:.0%}"
wins = [c for c in FIVE if above(R[c]["differences"]["lgbm, own minus cost, own"][part])]
flagged = sum(R[c]["results"]["cost, own"]["all_gpu_hours_top10pct"]["value"] for c in FIVE) / len(FIVE)
rate = "User's failure rate"
lead = [c for c in FIVE if above(R[c]["differences"]["lgbm, own minus user failure rate"][part])]
blocks["headline"] = (
    f"If an operator can review **10% of jobs**, a model trained on cost catches {at('jobs', 'Cost model', 10)} of failed GPU-hours, but the jobs it flags use "
    f"{flagged:.0%} of all GPU-hours. A plain failure classifier (LightGBM) catches {at('jobs', 'LightGBM', 10)}. If they can review jobs worth **25% of GPU-hours**, the order flips: "
    f"LightGBM catches {at('gpu_hours', 'LightGBM', 25)} and the cost model {at('gpu_hours', 'Cost model', 25)}, about what random picks would. "
    f"But the user's recent failure rate, with no model at all, catches {at('gpu_hours', rate, 25)}, and LightGBM is clearly better than it on only {len(lead)} of {len(FIVE)} clusters ({listed(lead)}).")
blocks["headline-note"] = (
    f"Averages over five clusters; Kalos is left out because ten jobs hold {R['kalos']['dataset']['costliest_10_failures_share']:.0%} of its failed GPU-hours. "
    f"At the 25% budget the classifier's lead over the cost model is clear on {listed(wins)}, and not on {listed([c for c in FIVE if c not in wins])}.")
lg, mlp = T, F["mlp"]["all"]["mean"]
scaled = M["mlp"]["attacks"]["scaled"]
costgap = [R[c]["results"]["cost, own"][k]["value"] for c in ("seren",) for k in (part, stop, skip)]
TM, fed = P3["transfer_mean"], {k: F[k]["all"]["mean"]["differences"] for k in kinds}
points = lambda m: f"{100 * m['value']:+.0f} points ({100 * m['interval'][0]:+.0f} to {100 * m['interval'][1]:+.0f})"
quick = [c for c, e in T.items() if e["models"]["logistic"]["curve"]["days_to_match"] == 1]
unclear = fed["mlp"]["fedavg minus local"][AP]
assert unclear["interval"][0] < 0 < unclear["interval"][1]  # the first sentence below says "no clear gain"

# Federated models that never saw the target organisation, against the user's rate
away = {(q, k): F[k][q] for q in ("helios", "acme") for k in kinds}
versus = lambda x: x["differences"]["fedavg minus user failure rate"]
short = {"helios": "Helios to Acme", "acme": "Acme to Helios"}
blocks["loo"] = table(
    ["Training to test", "Model", "FedAvg minus user's rate, AP", "Failed GPU-hours caught at the 25% budget, FedAvg minus user's rate, points"],
    [[groups[q], kinds[k], diff(versus(x["mean"])[AP]), cdiff(versus(x["mean"])[COST])] for (q, k), x in away.items()])
blocks["loo-clusters"] = table(
    ["Training to test", "Model", "Test cluster", "FedAvg minus user's rate, AP", "Failed GPU-hours caught at the 25% budget, FedAvg minus user's rate, points"],
    [[short[q], kinds[k], name(c), diff(versus(y)[AP]), cdiff(versus(y)[COST])] for (q, k), x in away.items() for c, y in x["clusters"].items()])
sure = [f"{kinds[k].replace('Log', 'log')}, {short[q]}" for (q, k), x in away.items() if above(versus(x["mean"])[AP])]
sure_cost = [f"{kinds[k].replace('Log', 'log')}, {short[q]}" for (q, k), x in away.items() if above(versus(x["mean"])[COST])]
weak = [f"{c.title()} with {kinds[k].replace('Log', 'log')}" for (q, k), x in away.items() for c, y in x["clusters"].items() if not above(versus(y)[AP])]
gain = lambda q, k: diff(versus(away[q, k]["mean"])[AP])
assert len(sure) == 4  # the sentence below says "both directions and both models"
blocks["answer"] = "\n".join([
    f"- **An established cluster gains no clear accuracy from federated learning.** For the small neural network (MLP), mean average precision (AP) is "
    f"{ap(mlp['methods']['fedavg'][AP])} with FedAvg and {ap(mlp['methods']['local'][AP])} when each cluster trains alone. FedAvg does match training on pooled data "
    f"({ap(mlp['methods']['pooled'][AP])}). FedProx does not help.",
    f"- **A federated model can help a cluster it never trained on.** With the whole target organisation left out, FedAvg beats the user's recent failure rate on mean AP "
    f"in both directions and with both models. Helios to Acme: {gain('helios', 'logistic')} with logistic regression and {gain('helios', 'mlp')} with the MLP. "
    f"Acme to Helios, which has only two clients: {gain('acme', 'logistic')} and {gain('acme', 'mlp')}. The gain is not clear for {' or '.join(weak)}. "
    f"In failed GPU-hours caught, the mean gain is clear in {len(sure_cost)} of 4 cases ({'; '.join(sure_cost)}).",
    f"- **Transfer, not federated: LightGBM trained on the other organisation's pooled logs** beats the user's rate on AP on "
    f"{rows[0][1].split(':')[0]} clusters. On {rows[1][1].split(':')[0]}, the cluster needs more than 7 days of its own data to match it. "
    f"With logistic regression, also trained on pooled logs, {listed(quick)} need only one day. We did not measure days to match for FedAvg.",
    f"- **The gain in GPU-hours is small.** At the 25% budget, FedAvg on all six clusters minus training alone is "
    f"{points(fed['logistic']['fedavg minus local'][COST])} for logistic regression and {points(fed['mlp']['fedavg minus local'][COST])} for the MLP.",
    f"- **One cluster can wreck a plain average.** Scaling its update cuts the MLP's mean AP by {-scaled['mean']['minus_plain_mean_without_attack'][AP]['value']:.2f}. "
    f"Median or trimmed mean removes almost all of that harm. Krum costs {-M['mlp']['no_attack']['krum']['minus_plain_mean'][AP]['value']:.3f} AP even when nobody attacks. "
    f"The defences were tested with one attacker, six similar clusters and three simple attacks, so this does not show general robustness.",
])
E = P3["earth_check"]["windows"]
drop = lambda k: E["14"][k] - E["30"][k]
earth = T["earth"]["models"]["lgbm"]["curve"]["windows"]
blocks["earth-note"] = (
    f"**Why Earth falls after 14 days.** Its LightGBM model matches at 14 days ({ap(earth['14']['score'][AP])}) but drops to {ap(earth['30']['score'][AP])} at 30, with all three seeds "
    f"({' / '.join(f'{v:.3f}' for v in E['14']['ap_by_seed'])} to {' / '.join(f'{v:.3f}' for v in E['30']['ap_by_seed'])}). By our rule a match must hold for every longer window, so Earth counts as "
    f"more than 30 days. Between day 14 and day 30, one user's burst enters the training data: the busiest user's share goes from {E['14']['busiest_user_share']:.0%} to "
    f"{E['30']['busiest_user_share']:.0%} of the jobs, and the failure rate goes from {E['14']['failure_rate']:.0%} to {E['30']['failure_rate']:.0%}. Most of the drop shows on the one test day "
    f"with the most failures: AP falls by {drop('ap_with_burst_day'):.2f} in day resamples that include it and by {drop('ap_without_burst_day'):.2f} in those that do not. "
    f"The training burst is the likely cause, but we did not retrain without it to check. Logistic regression barely moves "
    f"({ap(T['earth']['models']['logistic']['curve']['windows']['14']['score'][AP])} to {ap(T['earth']['models']['logistic']['curve']['windows']['30']['score'][AP])}).")
blocks["rule-check"] = (
    f"The job that crosses the 25% limit is counted in part. Stopping there or skipping it does not rescue the cost model on Seren: "
    f"{costgap[0]:.1%} in part, {costgap[1]:.1%} if we stop, {costgap[2]:.1%} if we skip.")

# Figure
COLORS = {"LightGBM": "s1", "Cost model": "s2", "User's failure rate": "s3"}
LIGHT = dict(surface="#ffffff", ink="#191919", soft="#666666", grid="#e6e6e6", s1="#257de0", s2="#f47230", s3="#00b894")
H, TOP, LEFT, SIDE = 200, 32, 44, 340
PANELS = (("jobs", "Failed GPU-hours caught, budget in jobs", 10), ("gpu_hours", "Failed GPU-hours caught, budget in GPU-hours", 25))


def panel(budget, title, at_):
    x, y = lambda i: LEFT + SIDE * i / 100, lambda v: TOP + H * (1 - v)
    out = [f'<text x="{LEFT}" y="16" class="title">{title}</text>']
    for v in (0, .25, .5, .75, 1):
        out.append(f'<path d="M{LEFT} {y(v):.1f}h{SIDE}" class="grid"/><text x="{LEFT - 8}" y="{y(v) + 4:.1f}" class="soft" text-anchor="end">{v:.0%}</text>'
                   f'<text x="{x(100 * v):.0f}" y="{y(0) + 20:.0f}" class="soft" text-anchor="middle">{v:.0%}</text>')
    out.append(f'<path d="M{LEFT} {y(0):.1f}L{LEFT + SIDE} {y(1):.1f}" class="ref"/><path d="M{x(at_):.1f} {y(0):.1f}V{y(1):.1f}" class="limit"/>')
    curves = CURVES["mean_without_kalos"][budget]
    for m, c in COLORS.items():
        out.append(f'<path class="line {c}" d="M' + "L".join(f"{x(i):.1f} {y(v):.1f}" for i, v in enumerate(curves[m])) + '"/>')
    spots, labels = sorted(COLORS, key=lambda m: -curves[m][at_]), []
    for m in spots:
        labels.append(max(y(curves[m][at_]) + 4, labels[-1] + 14 if labels else 0))
        out.append(f'<circle cx="{x(at_):.1f}" cy="{y(curves[m][at_]):.1f}" r="4.5" class="dot {COLORS[m]}"/>')
    for m, ly in zip(spots, labels):
        side = -1 if curves[m][at_] > .4 else 1
        out.append(f'<text x="{x(at_) + 9 * side:.1f}" y="{ly + (-6 if side < 0 else 6):.1f}" class="value" text-anchor="{"end" if side < 0 else "start"}">{curves[m][at_]:.0%}</text>')
    out.append(f'<text x="{LEFT + SIDE / 2:.0f}" y="{y(0) + 40:.0f}" class="soft" text-anchor="middle">Share of {"jobs" if budget == "jobs" else "GPU-hours"} reviewed</text>')
    return "".join(out)


def readme_figure(css):
    key = "".join(f'<path d="M{LEFT + 150 * k} 14h18" class="line {c}"/><text x="{LEFT + 24 + 150 * k}" y="18" class="ink">{html.escape(m)}</text>' for k, (m, c) in enumerate(COLORS.items()))
    key += f'<path d="M{LEFT + 450} 14h18" class="ref"/><text x="{LEFT + 474}" y="18" class="ink">Random picks</text>'
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 830 320" role="img" aria-label="Share of failed GPU-hours caught against the review budget. '
            'The cost model leads when the budget counts jobs; LightGBM and the user failure rate lead when it counts GPU-hours.">'
            f'{css}<rect width="830" height="320" class="bg"/>{key}' + "".join(f'<g transform="translate({415 * k} 36)">{panel(*p)}</g>' for k, p in enumerate(PANELS)) + "</svg>")


def page_figure():
    line = lambda c: f'<svg width="20" height="10" aria-hidden="true"><path d="M1 5h18" class="{c}"/></svg>'
    key = "".join(f"<span>{line('line ' + c)}{html.escape(m)}</span>" for m, c in COLORS.items()) + f"<span>{line('ref')}Random picks</span>"
    panels = "".join(
        f'<svg class="panel" viewBox="0 0 400 280" data-panel="{b}" data-left="{LEFT}" data-side="{SIDE}" role="group" aria-label="{title}">{panel(b, title, at_)}'
        f'<path class="cross" d="M0 {TOP}v{H}"/><rect x="{LEFT}" y="{TOP}" width="{SIDE}" height="{H}" fill="transparent" tabindex="0" role="slider" '
        f'aria-label="{title}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{at_}"/></svg>' for b, title, at_ in PANELS)
    return f'<div class="key">{key}</div><div class="panels">{panels}</div>'


SHAPES = ("text{font:12px system-ui,'Segoe UI',Arial,sans-serif}.bg{fill:var(--surface)}.ink,.title,.value{fill:var(--ink)}.soft{fill:var(--soft)}"
          ".title{font-size:14px;font-weight:600}.value{font-weight:600}.grid{stroke:var(--grid)}.line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}"
          ".ref{fill:none;stroke:var(--soft);stroke-width:1.5;stroke-dasharray:6 4}.limit{stroke:var(--soft);stroke-width:1}.cross{stroke:var(--ink);visibility:hidden}"
          ".line.s1{stroke:var(--s1)}.line.s2{stroke:var(--s2)}.line.s3{stroke:var(--s3)}.dot{stroke:var(--surface);stroke-width:2}"
          ".dot.s1{fill:var(--s1)}.dot.s2{fill:var(--s2)}.dot.s3{fill:var(--s3)}")
flat = re.sub(r"var\(--(\w+)\)", lambda m: LIGHT[m[1]], SHAPES)
Path("docs/budget-figure.svg").write_text(readme_figure(f"<style>{flat}</style>") + "\n", encoding="utf-8", newline="\n")

# Static page: the same blocks as HTML
bold = lambda t: re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html.escape(t, quote=False))


def as_html(block):
    lines = block.split("\n")
    if block.startswith("- "):
        return "<ul>" + "".join(f"<li>{bold(v[2:])}</li>" for v in lines) + "</ul>"
    if not block.startswith("|"):
        return f"<p>{bold(block)}</p>"
    cells = [[v.strip() for v in line.strip("|").split("|")] for line in lines]
    row = lambda r, tag: "<tr>" + "".join(f"<{tag}{'' if i or tag == 'th' else ' class=first'}>{bold(v)}</{tag}>" for i, v in enumerate(r)) + "</tr>"
    return f"<p class=swipe>Swipe the table sideways to see every column.</p><div class=scroll><table><thead>{row(cells[0], 'th')}</thead><tbody>{''.join(row(r, 'td') for r in cells[2:])}</tbody></table></div>"


page = Path("scripts/page.html").read_text(encoding="utf-8").replace("{{figure}}", page_figure())
page = re.sub(r"\{\{([\w-]+)\}\}", lambda m: as_html(blocks[m[1]]), page)
Path("web/index.html").write_text(page, encoding="utf-8", newline="\n")
Path("web/style.css").write_text(re.sub(r"(/\* figure \*/\n).*", lambda m: m[1] + SHAPES, Path("web/style.css").read_text(encoding="utf-8")) , encoding="utf-8", newline="\n")
Path("web/curves.json").write_text(json.dumps({b: {m: [round(v, 4) for v in c] for m, c in p.items()} for b, p in CURVES["mean_without_kalos"].items()}) + "\n",
                                   encoding="utf-8", newline="\n")

used = set()
for path in map(Path, ("README.md", "docs/more-results.md", "docs/interview-guide.md")):
    text = path.read_text(encoding="utf-8")
    for key in re.findall(r"<!-- ([\w-]+) -->", text):
        text = re.sub(rf"(<!-- {key} -->\n).*?(<!-- /{key} -->)", lambda m: m[1] + blocks[key] + "\n" + m[2], text, flags=re.S)
        used.add(key)
    path.write_text(text, encoding="utf-8", newline="\n")
print("not shown in any document:", sorted(set(blocks) - used) or "none")
