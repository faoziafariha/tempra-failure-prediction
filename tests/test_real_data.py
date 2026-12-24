import http.server
import threading
import zipfile

import numpy as np
import pandas as pd
import pytest

from tempra import asi
from tempra.acme import chronological, features, moments
from tempra.data import load_jsonl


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


def pod(name, states, start=0):
    return [dict(pod_id=name, workload_id=None, cluster_id="c", state_public=s, job_type_public="training",
                 gpu_spec_public="g", priority_class="HP", gpu_request=1., avg_gpu_sm_util=.5,
                 avg_cpu_request_util=.2, used_gpu_hours=1., ready_status=True, t=start + i) for i, s in enumerate(states)]


def test_windows_labels():
    rows = pd.DataFrame(pod("fail", ["Running"] * 10 + ["Failed"]) + pod("ok", ["Running"] * 30)
                        + pod("gone", ["Running"] * 9) + pod("done", ["Running"] * 9 + ["Succeeded"]))
    out = list(asi.windows(rows))
    by = lambda n: [w["label"] for w in out if w["group"] == f"c:{n}"]
    assert by("fail") == [1] and by("done") == [0] and by("gone") == []
    assert by("ok") == [0, 0, 0] and all(w["cutoff"] + 6 <= 29 for w in out)


def test_windows_refuse_trace_without_state_labels():
    """Real day 0 has state_public == "Unknown" everywhere; that must not become zero or negative windows."""
    with pytest.raises(ValueError, match="No usable labels"):
        list(asi.windows(pd.DataFrame(pod("p", ["Unknown"] * 24))))


def test_audit_separates_failures_recoveries_and_vanished_pods():
    rows = pd.DataFrame(pod("fails", ["Running"] * 3 + ["Failed"], 1) + pod("recovers", ["Failed", "Running"], 2)
                        + pod("vanishes", ["Unknown"] * 2) + pod("stays", ["Running"] * 10))
    out = asi.audit(rows.sample(frac=1, random_state=0))
    assert out["final_states"] == {"Running": 2, "Failed": 1, "Unknown": 1}
    assert out["pods_ever_failed"] == 2 and out["pods_failed_then_other_state"] == 1
    assert out["pods_vanished_without_terminal_state"] == 2           # "recovers" and "vanishes"
    assert out["pods_cut_at_start"] == 2 and out["pods_cut_at_end"] == 1 and out["pods_fully_observed"] == 2
    assert out["by_cluster"][0]["failed"] == 1 and out["missing_share"]["workload_id"] == 1


@pytest.fixture
def server(tmp_path):
    frame = pd.DataFrame(pod("p", ["Running"])).drop(columns="t")
    cpu = frame.assign(gpu_request=0.)
    with zipfile.ZipFile(tmp_path / "pods.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for day in range(3):
            z.writestr(f"asi_opensource_pod_hourly/day={day}/hour=05/part-000.parquet",
                       pd.concat([frame, cpu]).to_parquet())
    body, state = (tmp_path / "pods.zip").read_bytes(), {"ranges": True}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()

        def do_GET(self):
            a, b = map(int, self.headers["Range"][6:].split("-"))
            data = body[a:b + 1] if state["ranges"] else body
            self.send_response(206 if state["ranges"] else 200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/pods.zip", state
    httpd.shutdown()


def test_fetch_reads_only_requested_days(server, tmp_path):
    asi.fetch(server[0], range(1, 2), tmp_path / "out", ["training"])
    rows = asi.load(tmp_path / "out")
    assert len(rows) == 1 and rows.t.tolist() == [29]                # CPU-only pod removed


def test_fetch_refuses_full_download(server, tmp_path):
    server[1]["ranges"] = False
    with pytest.raises(RuntimeError):
        asi.fetch(server[0], range(1), tmp_path / "out", ["training"])


def test_windows_feed_existing_trainer(tmp_path):
    rows = pd.DataFrame(sum([pod(f"p{i}", ["Running"] * 12 + ["Failed" if i % 3 == 0 else "Running"] * 8, i)
                             for i in range(40)], []))
    asi_dir = tmp_path / "asi"
    asi_dir.mkdir()
    rows.to_parquet(asi_dir / "0.parquet")
    asi.main(["windows", "--input", str(asi_dir), "--output", str(tmp_path / "w.jsonl")])
    data = load_jsonl(tmp_path / "w.jsonl")
    assert data["resources"].shape[1:] == (8, 2) and set(data["labels"]) == {0., 1.}
