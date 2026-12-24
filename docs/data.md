# Prepared data contract

The repository trains on prepared JSONL windows. It does not download, parse, or claim to reproduce Google Cluster Trace 2019. For the Alibaba 2026 trace, `python -m tempra.asi windows` produces this format; the notes below describe the Google trace.

Each JSONL line must have this structure (example below abbreviates sequences; actual windows require at least 8 time steps):

```json
{"group":"cell-a:collection-123","cutoff":1800000000,"horizon":300000000,"observed_until":2100000000,"resources":[[0.12,0.08],[0.14,0.09]],"events":[4,0],"label":0}
```

Use one shared sequence length and horizon for every record. `resources` has CPU then memory; `events` has one integer per resource bin. All times share a consistent unit (Google timestamps are microseconds). `observed_until` certifies complete outcome observation, not just the latest resource measurement. `group` must identify the related collection, including cell identity; do not group each window independently. The validator cannot verify this provenance.

## Preparing trace windows upstream

1. Read the [official schema](https://github.com/google/cluster-data/blob/master/clusterdata_trace_format_v3.proto). Join usage/events by cell, collection ID and instance index; segment scheduling attempts to avoid merging restarts or machine changes. Choose a bounded subset first. Downloading or querying the full trace is outside this project.
2. Select prediction cutoffs using a fixed cadence while a task attempt is active. Build equal-width resource bins strictly before each cutoff; only include a usage interval if its end time is already observed. Use `average_usage.cpus` and `average_usage.memory` in their trace units. They are normalized trace quantities, not literal CPU utilization percentages. Do not normalize using future values.
3. Align known nonterminal events to bins by event timestamp. Token 0 means no new event. Google type k becomes model token k+1: SUBMIT=1, QUEUE=2, ENABLE=3, SCHEDULE=4, EVICT=5, UPDATE_PENDING=10, UPDATE_RUNNING=11. Multiple events in a bin require a declared rule, such as retaining the last event. This loses information and is a documented simplification.
4. Label a window 1 only if FAIL occurs in `(cutoff, cutoff + horizon]`. Label it 0 only when the full horizon is observable without a FAIL in the same attempt. Define competing termination handling before analysis. A conservative option is excluding FINISH/KILL/LOST/EVICT attempts ending within the horizon, with the resulting selection bias documented. Never relabel missing outcomes as successful tasks.
5. Remove post-terminal windows, uncertain/missing transitions, and right-censored horizons. Never include FAIL, FINISH, KILL or LOST as input tokens. Exclude identifiers, eventual duration, terminal resource values, or future event counts from features. Missing resource bins should cause exclusion for this fixed-length prototype; do not interpolate from the future.
6. Write JSONL with the contract above. Record extraction dates, cell selection, bin width, lookback, horizon, exclusions, event aggregation and counts in a dataset manifest. Run `python -m tempra.cli train --data data/windows.jsonl`.

## Split controls and limits

Cutoff quantiles establish chronological boundaries. Groups appearing in multiple partitions are dropped. Label horizons crossing either subsequent boundary are also dropped. The loader checks dimensions, allowed event tokens, binary labels, finite values, constant positive horizon, and full-horizon observation. Each partition must contain both labels.

These checks do not prove valid labeling, absence of duplicates inside a partition, or independence of nearby windows. Report collection-level confidence intervals, lead time, performance per cell, and a cross-cell holdout before making research claims. Machine IDs are not modeled or grouped here; correlated machine effects remain a limitation. Persist raw export manifests and inspect preparation code independently.
