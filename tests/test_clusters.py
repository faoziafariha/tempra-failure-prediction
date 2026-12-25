import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from failbudget.clusters import CLUSTERS, Cluster, day_draws, evaluate, fit_sequence, histories, load, ranked, report_cluster, training_sets, within_budget
from failbudget.model import SequenceModel


def random_jobs(n=300, seed=0):
    rng = np.random.default_rng(seed)
    submit = np.sort(rng.integers(0, 5000, n)).astype(float)
    duration = rng.integers(0, 900, n)
    gpus = rng.integers(1, 9, n)
    failed = rng.integers(0, 2, n)
    return pd.DataFrame(dict(user=rng.choice(list("abc"), n), gpu_num=gpus, node_num=1, cpu_num=8, type="Other",
                             duration=duration, gpu_time=duration * gpus, failed=failed, cancelled=0,
                             submit_s=submit, end_s=submit + duration, day=(submit // 500).astype(int)))


def test_histories_match_brute_force_and_only_use_ended_jobs():
    jobs = random_jobs()
    out = histories(jobs, 20)
    for i, row in jobs.iterrows():
        ended = jobs[(jobs.user == row.user) & (jobs.end_s < row.submit_s)].sort_values("end_s", kind="stable")
        expected = ended.index[-20:].tolist()
        assert out[i][out[i] >= 0].tolist() == expected and (out[i][:20 - len(expected)] == -1).all()


def test_sequence_ignores_own_and_future_outcomes():
    jobs = random_jobs()
    changed = jobs.copy()
    changed.loc[150:, "failed"] = 1 - changed.loc[150:, "failed"]
    a, b = Cluster(jobs).sequence(np.arange(151)), Cluster(changed).sequence(np.arange(151))
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)


def test_weighted_ranking_equals_sklearn_under_ties_and_resampling():
    rng = np.random.default_rng(1)
    y, p, w = rng.integers(0, 2, 400), rng.integers(0, 15, 400) / 15, rng.integers(0, 4, 400)
    ap, auc = ranked(y, p, [w])[0]
    assert ap == pytest.approx(average_precision_score(np.repeat(y, w), np.repeat(p, w)))
    assert auc == pytest.approx(roc_auc_score(np.repeat(y, w), np.repeat(p, w)))


def test_cost_shares():
    y, hours, p = np.array([1, 0, 1, 0] * 5), np.array([10., 10, 0, 0] * 5), np.zeros(20)
    p[0] = 1  # top 5% and 10% of 20 jobs = 1 and 2 jobs; stable order puts job 1 second
    counts, index = day_draws(np.arange(20) // 4, draws=5)
    out = evaluate([p], y, hours, counts, index)
    assert out["failed_gpu_hours_top5pct"][0] == pytest.approx(.2) and out["all_gpu_hours_top10pct"][0] == pytest.approx(.2)
    # Budget = 25 of 100 GPU-hours: job 0 (failed, 10h), job 1 (fine, 10h), then half of job 4 (failed, 10h).
    assert out["failed_gpu_hours_equal_budget"][0] == pytest.approx(15 / 50)
    assert out["jobs_flagged_equal_budget"][0] == pytest.approx(4.5 / 20)  # jobs 2 and 3 used no GPU time


def test_budget_rules_for_the_job_that_crosses_the_limit():
    hours = np.array([10., 60, 10, 10, 10])  # limit = 25 of 100
    assert within_budget(hours, "stop").tolist() == [True, False, False, False, False]
    assert within_budget(hours, "skip").tolist() == [True, False, True, False, False]


def test_others_never_contains_the_target():
    for name, members, targets in training_sets():
        assert (targets[0] in members) != name.startswith("others")
    assert len(training_sets()) == 13 and len(CLUSTERS) == 6


def test_helios_loader(tmp_path):
    (tmp_path / "Earth").mkdir()
    row = dict(job_id=1, user="u", vc="v", gpu_num=4, cpu_num=8, node_num=1, state="FAILED",
               submit_time="2020-04-01 08:00:00", start_time="2020-04-01 08:00:00", end_time="2020-04-01 08:10:00",
               duration=600, queue=0)
    rows = [row, dict(row, state="SUSPENDED"), dict(row, state="RUNNING"), dict(row, gpu_num=0), dict(row, state="CANCELLED")]
    pd.DataFrame(rows).to_csv(tmp_path / "Earth" / "cluster_log.csv", index=False)
    jobs = load("earth", None, tmp_path)
    assert jobs.failed.tolist() == [1, 0] and jobs.cancelled.tolist() == [0, 1] and jobs.gpu_time.tolist() == [2400, 2400]
    assert jobs.submit_s[0] == pd.Timestamp("2020-04-01", tz="UTC").timestamp()  # 08:00 in China


def test_masked_model_ignores_padding_and_accepts_no_history():
    torch.manual_seed(0)
    model = SequenceModel(channels=4, tokens=4, static=3).eval()
    x, e, mask = torch.randn(2, 20, 4), torch.ones(2, 20, dtype=torch.long), torch.ones(2, 20, dtype=torch.bool)
    mask[0, :15] = mask[1] = False
    out, weights = model(x, e, torch.randn(2, 3), mask)
    assert torch.isfinite(out).all() and weights[0, :15].max() < 1e-6


def test_report_survives_an_empty_size_group(tmp_path):
    jobs = random_jobs(600)
    jobs["gpu_num"] = 8
    cluster = Cluster(jobs)
    cluster.save(tmp_path / "kalos")
    np.savez(tmp_path / "lgbm-own-kalos-0.npz", kalos=np.random.default_rng(0).random(len(cluster.split[2])))
    part, _ = report_cluster("kalos", tmp_path, None, None)
    assert part["by_size"]["1 GPU"] == dict(jobs=0) and part["by_size"]["8+ GPUs"]["jobs"] == len(cluster.split[2])
    assert "lgbm, own minus user failure rate" in part["differences"]


def test_sequence_fit_is_reproducible():
    data = {"a": Cluster(random_jobs(600))}  # small, so kept in memory
    runs = [fit_sequence(data, ["a"], 0, steps=4, batch=32, every=2)("a", data["a"].split[2]) for _ in range(2)]
    np.testing.assert_allclose(runs[0], runs[1], atol=1e-6)


def test_history_summary_matches_sequence():
    c = Cluster(random_jobs())
    rows = np.arange(len(c.y))
    x = c.with_history(rows)
    failed = np.array([np.nan if (h < 0).all() else c.y[h[h >= 0]].mean() for h in c.history])
    np.testing.assert_allclose(x["past_34"], failed, atol=1e-6)  # 5 jobs x 6 fields, then 6 means
    np.testing.assert_allclose(x["past_28"], np.where(c.history[:, -1] >= 0, c.y[c.history[:, -1]], np.nan))
