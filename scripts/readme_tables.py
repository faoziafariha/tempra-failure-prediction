"""Rewrite the README tables between <!-- name --> and <!-- /name --> from docs/cluster-results.json."""
import json
import re
from pathlib import Path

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
    "tempra": table(["Cluster", "Own data", "All six", "Other five"],
                    [[name(c)] + [diff(p["differences"][f"tempra, {t} minus lgbm_history, {t}"]["average_precision"])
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
path = Path("README.md")
text = path.read_text(encoding="utf-8")
for key, body in blocks.items():
    text, n = re.subn(rf"(<!-- {key} -->\n).*?(\n<!-- /{key} -->)", lambda m: m[1] + body + m[2], text, flags=re.S)
    assert n == 1, key
path.write_text(text, encoding="utf-8")
