"""Alibaba ASI GPU trace (cluster-trace-gpu-v2026, OSDI'26) -> TEMPRA windows.

  python -m tempra.asi fetch --days 0-6 --output data/asi          # partial download
  python -m tempra.asi audit --input data/asi                      # look at labels BEFORE training
  python -m tempra.asi windows --input data/asi --output data/windows.jsonl

The pod table is one ~352 GB zip, but zip files are seekable: `fetch` uses HTTP range requests to
read only the requested days, and keeps only GPU pods of the chosen job types.
"""
import argparse
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

URL = ("https://tre-clusterdata.oss-cn-hangzhou.aliyuncs.com/cluster-trace-gpu-v2026/data/"
       "asi_opensource_pod_hourly.zip")
COLUMNS = ["pod_id", "workload_id", "cluster_id", "state_public", "job_type_public", "gpu_spec_public",
           "priority_class", "gpu_request", "avg_gpu_sm_util", "avg_cpu_request_util"]


class RangeFile(io.RawIOBase):
    """Read-only seekable view of a remote file."""
    def __init__(self, url):
        self.url, self.position, self.downloaded = url, 0, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer):
        end = min(self.position + len(buffer), self.size) - 1
        if end < self.position:
            return 0
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.position}-{end}"})
        with urllib.request.urlopen(request, timeout=300) as r:
            if r.status != 206:
                raise RuntimeError("Server ignored the Range header; refusing to download the full archive")
            data = r.read()
        buffer[:len(data)] = data
        self.position += len(data)
        self.downloaded += len(data)
        return len(data)


def fetch(url, days, output, job_types):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    remote = RangeFile(url)
    with zipfile.ZipFile(io.BufferedReader(remote, 8 << 20)) as archive:
        for name in sorted(archive.namelist()):
            match = re.search(r"day=(\d+)/hour=(\d+)/.*\.parquet$", name)
            if not match or int(match[1]) not in days:
                continue
            t = int(match[1]) * 24 + int(match[2])
            target = output / f"{t:05d}-{Path(name).stem}.parquet"
            if target.exists():
                continue
            frame = pd.read_parquet(io.BytesIO(archive.read(name)), columns=COLUMNS)
            frame = frame[(frame.gpu_request > 0) & frame.job_type_public.isin(job_types)].copy()
            frame["t"] = t
            frame.to_parquet(target)
            print(f"day {match[1]} hour {match[2]}: kept {len(frame):,} rows, "
                  f"{remote.downloaded / 1e9:.2f} GB downloaded", flush=True)


def load(folder):
    files = sorted(Path(folder).glob("*.parquet"))
    if not files:
        raise ValueError(f"No parquet files in {folder}; run fetch first")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def audit(rows):
    pods = rows.sort_values("t").groupby("pod_id").agg(last=("state_public", "last"), hours=("t", "nunique"),
                                                       cluster=("cluster_id", "first"))
    return dict(rows=len(rows), pods=len(pods), hours_covered=int(rows.t.nunique()),
                last_state=pods["last"].value_counts().to_dict(),
                pods_seen_8h_or_more=int((pods.hours >= 8).sum()),
                failed_pods_seen_8h_or_more=int(((pods.hours >= 8) & (pods["last"] == "Failed")).sum()),
                clusters=[dict(cluster=c, pods=len(g), failed=int((g["last"] == "Failed").sum()))
                          for c, g in sorted(pods.groupby("cluster"), key=lambda item: -len(item[1]))])


def windows(rows, steps=8, horizon=6, stride=6):
    """Hourly windows of a running pod; label = first Failed state within (cutoff, cutoff + horizon].

    Dropped as unknown: horizon past the last downloaded hour, and pods that vanish without a
    terminal state. Windows need `steps` consecutive Running hours, so short jobs are not covered.
    Resources are (GPU SM utilisation, CPU utilisation of request).
    """
    end = int(rows.t.max())
    for pod, g in rows.sort_values("t").groupby("pod_id", sort=False):
        g = g.drop_duplicates("t", keep="last")
        t, state = g.t.to_numpy(), g.state_public.to_numpy()
        terminal = np.flatnonzero(np.isin(state, ["Failed", "Succeeded"]))
        stop = int(t[terminal[0]]) if len(terminal) else None
        outcome = state[terminal[0]] if len(terminal) else None
        values = g[["avg_gpu_sm_util", "avg_cpu_request_util"]].to_numpy(float)
        group = f"{g.cluster_id.iloc[0]}:{g.workload_id.iloc[0] if pd.notna(g.workload_id.iloc[0]) else pod}"
        for i in range(steps - 1, len(t), stride):
            cutoff, past = int(t[i]), slice(i - steps + 1, i + 1)
            if cutoff + horizon > end or (stop is not None and cutoff >= stop):
                break
            if (t[i] - t[i - steps + 1] != steps - 1 or (state[past] != "Running").any()
                    or not np.isfinite(values[past]).all()):
                continue
            ends = stop is not None and stop <= cutoff + horizon
            if not ends and not ((t >= cutoff + horizon) & (state != "Unknown")).any():
                continue
            events = [0] * steps
            if i - steps + 1 == 0 or state[i - steps] != "Running":
                events[0] = 4  # first Running hour = SCHEDULE
            yield dict(group=group, cluster=str(g.cluster_id.iloc[0]), cutoff=cutoff, horizon=horizon,
                       observed_until=end, resources=values[past].tolist(), events=events,
                       label=int(ends and outcome == "Failed"))


def parse_days(text):
    first, _, last = text.partition("-")
    return range(int(first), int(last or first) + 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--days", type=parse_days, default=range(0, 1))
    f.add_argument("--output", default="data/asi")
    f.add_argument("--job-types", nargs="+", default=["training"])
    f.add_argument("--url", default=URL)
    a = sub.add_parser("audit")
    a.add_argument("--input", default="data/asi")
    w = sub.add_parser("windows")
    w.add_argument("--input", default="data/asi")
    w.add_argument("--output", default="data/windows.jsonl")
    w.add_argument("--steps", type=int, default=8)
    w.add_argument("--horizon", type=int, default=6)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch(args.url, args.days, args.output, args.job_types)
    elif args.command == "audit":
        print(json.dumps(audit(load(args.input)), indent=2))
    else:
        count = positive = 0
        with open(args.output, "w", encoding="utf-8") as out:
            for row in windows(load(args.input), args.steps, args.horizon):
                out.write(json.dumps(row) + "\n")
                count, positive = count + 1, positive + row["label"]
        print(f"{count:,} windows, {positive:,} followed by failure")


if __name__ == "__main__":
    main()
