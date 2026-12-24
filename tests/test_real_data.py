
import numpy as np
import pandas as pd

from failbudget.acme import chronological, features, moments


def jobs(rows):
    frame = pd.DataFrame(rows, columns=["submit_s", "end_s", "user", "failed"])
    return frame.assign(gpu_num=8, node_num=1, cpu_num=64, type="Eval")


def test_history_ignores_jobs_still_running():
    x = features(jobs([(0, 100, "a", 1), (50, 60, "a", 0), (100, 110, "a", 0), (101, 120, "a", 0)]))
    assert np.isnan(x.fail_last20[1]) and x.active_jobs[1] == 1      # job 0 has not ended
    assert x.fail_last20[2] == 0                                     # ends exactly at submission: unseen
    assert x.fail_last20[3] == 0.5 and x.fail_last1[3] == 1          # now job 0's failure is known


def test_features_do_not_depend_on_own_or_future_outcome():
    rows = [(i * 10, i * 10 + 35, "ab"[i % 2], i % 3 == 0) for i in range(40)]
    changed = [r if i < 20 else (r[0], r[1], r[2], not r[3]) for i, r in enumerate(rows)]
    pd.testing.assert_frame_equal(features(jobs(rows))[:21], features(jobs(changed))[:21])


def test_split_drops_jobs_with_outcome_unknown_at_boundary():
    frame = jobs([(i, 1000 if i == 3 else i + .1, "a", 0) for i in range(100)])
    train, val, test = chronological(frame)
    assert 3 not in train and max(train) < min(val) and max(val) < min(test)


def test_federated_moments_equal_pooled():
    parts = [np.random.default_rng(i).normal(i, 2, (50 + i, 3)) for i in range(3)]
    mean, std = moments(parts)
    pooled = np.concatenate(parts)
    np.testing.assert_allclose(mean, pooled.mean(0))
    np.testing.assert_allclose(std, pooled.std(0), atol=1e-5)
