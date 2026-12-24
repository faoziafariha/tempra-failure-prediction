from types import SimpleNamespace

import numpy as np
import pytest
import torch

from failbudget.clusters import Cluster, day_draws, evaluate
from failbudget.federated import CLUSTERS, aggregate, average, first_days, fit_network, poison, score, tasks, train
from test_clusters import random_jobs


def test_aggregation_rules():
    honest = torch.tensor([[1., 10.], [1.1, 10.1], [.9, 9.9], [1., 10.2], [1.05, 9.8]])
    all_six = torch.cat([honest, torch.tensor([[1000., -1000.]])])
    assert aggregate(all_six, "mean")[0] > 100
    for rule in ("median", "trimmed", "krum"):
        assert torch.allclose(aggregate(all_six, rule), torch.tensor([1., 10.]), atol=.2)
    assert any(torch.equal(aggregate(all_six, "krum"), h) for h in honest)
    torch.testing.assert_close(aggregate(torch.tensor([[1.], [2.], [3.], [9.]]), "median"), torch.tensor([2.5]))
    with pytest.raises(ValueError):
        aggregate(honest[:4], "krum")


def test_poison():
    y, lost = np.array([1] * 20 + [0] * 5), np.arange(25.)
    assert (poison(y, lost, "flip") == 1 - y).all() and (poison(y, lost, "scaled") == 1 - y).all()
    assert np.flatnonzero(poison(y, lost, "costly") != y).tolist() == [18, 19] and y.sum() == 20


def linear_clients(n=3, seed=0):
    rng = np.random.default_rng(seed)
    xs = [rng.normal(size=(800, 4)).astype(np.float32) for _ in range(n)]
    return [(x, (x[:, 0] > 0).astype(int)) for x in xs]


def test_scaled_attack_breaks_the_mean_but_not_the_median():
    clients = linear_clients(5)
    clients.append((clients[0][0], 1 - clients[0][1]))
    x, y = linear_clients(1, seed=9)[0]
    right = lambda rule, **k: ((train(clients, "logistic", 0, rule=rule, rounds=5, steps=20, **k)[0](torch.from_numpy(x))
                                .squeeze(-1).detach().numpy() > 0) == y).mean()
    assert right("mean", attacker=5, attack="scaled") < .5 < .9 < right("median", attacker=5, attack="scaled")


def test_strong_prox_keeps_the_model_near_its_start():
    clients = linear_clients()
    norm = lambda mu: torch.nn.utils.parameters_to_vector(
        train(clients, "logistic", 0, mu=mu, rounds=3, steps=30)[0].parameters()).norm()
    assert norm(100.) < norm(0.)


def test_first_days_use_only_finished_jobs():
    c = Cluster(random_jobs(2000).assign(submit_s=lambda d: d.submit_s * 200, end_s=lambda d: d.submit_s + d.duration))
    rows, fit, stop = first_days(c, 3)
    cut = c.end.min() + 3 * 86400
    assert len(rows) and (c.submit[rows] < cut).all() and (c.end[rows] < cut).all()
    assert c.end[fit].max() < c.submit[stop].min()
    with pytest.raises(ValueError):
        first_days(c, 11)


def test_score_agrees_with_phase_two():
    c = Cluster(random_jobs(600))
    p = np.random.default_rng(0).random(len(c.test)).round(2)
    counts, index = day_draws(c.day[c.test])
    old, new = evaluate([p], c.y[c.test], c.hours[c.test], counts, index), score(c, p, "seren")
    np.testing.assert_allclose(new[0], old["average_precision"])
    np.testing.assert_allclose(new[1], old["failed_gpu_hours_equal_budget"])


def test_kalos_is_left_out_of_cost_averages_only():
    scores = {c: np.full((2, 1), float(i)) for i, c in enumerate(CLUSTERS)}
    ap, cost = average(scores, list(CLUSTERS))[:, 0]
    assert ap == pytest.approx(2.5) and cost == pytest.approx((0 + 2 + 3 + 4 + 5) / 5)


def test_scaling_and_checkpoints_never_read_test_rows():
    data = {n: Cluster(random_jobs(600, i)) for i, n in enumerate(("seren", "kalos"))}
    before = fit_network(data, ["seren", "kalos"], "logistic", 0, rounds=2, steps=3)[1]
    for c in data.values():
        c.x, c.y = c.x.copy(), c.y.copy()
        c.x[c.test] += 1000
        c.y[c.test] = 1 - c.y[c.test]
    assert fit_network(data, ["seren", "kalos"], "logistic", 0, rounds=2, steps=3)[1] == before


def test_task_count_matches_the_plan():
    names = tasks(["C"], None)
    assert len(names) == len(set(names)) == 2 * 3 * 4 * (1 + 3 * 6)


def test_clock_starts_at_first_finished_job():
    day = 86400
    c = SimpleNamespace(submit=np.array([0, 10, 11, 12]) * day, end=np.array([14, 11, 12, 13]) * day, test=np.array([3]))
    assert all(len(v) == 0 for v in first_days(c, 1, "days0"))  # nothing had finished: no data, no crash
    c.submit[3] = 20 * day
    assert len(first_days(c, 2)[0]) == 2
