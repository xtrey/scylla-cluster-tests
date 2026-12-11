# Mini-Plan: Can LSM Reach a 3 ms and a 1 ms P99, and at What Throughput

**Date:** 2026-12-11
**Estimated LOC:** ~20 (reuses the configs of the logstor plan)
**Related PR:** #16837 (dependency), Jira: SCYLLADB-2451 (epic)

## Problem
The logstor plan (`2026-12-11-logstor-throughput-at-latency-target.md`) measures LSM only at
the rates that logstor reaches. It does not show whether LSM can reach a P99 of 3 ms and of
1 ms on its own, and at which throughput. Without that, the comparison has no LSM reference
point for the same latency targets.

## Approach
The same method as the logstor plan, on LSM only.

Flow for one workload:
`populate -> conditioning -> unthrottled step (LSM ceiling C) -> throttled ladder
derived from C -> pick T3 and T1 (or "not reached") -> report`

- Same cluster (4 x i4i.4xlarge, RF 2, 1000 connections per shard), same 5 workloads (W1-W5),
  same row shape, same pass criterion: the achieved rate is within 2% of the offered rate, and
  the P99 of every operation type is at or under the target.
- Step 1: one unthrottled run per workload gives the LSM ceiling C.
- Step 2: a ladder at 0.1-0.8 x C, 15 minutes per step. The LSM latencies at the logstor
  rates (logstor plan, step 3) are already known, so the ladder can be denser around them.
- If no step passes for 1 ms, add steps down to 0.05 x C. If those also fail, the result is
  "not reached", with the lowest P99 seen and the rate where it was seen.
- No LSM tuning (compaction strategy, cache size, commitlog mode) in this task. If 1 ms is
  not reached, list the tuning knobs to try as a follow-up.

**Report.** One table per workload: LSM C, T3, T1 (or "not reached"), next to the logstor
C, T3 and T1 from the logstor plan, with an Argus link per run.

## Open decisions
The same as the logstor plan: the meaning of "1000 connections per shard", which latency is
measured, the row shape and the cache. Use the answers given there, so both tasks compare.

## Files to Modify
- None new beyond the logstor plan: the runs use
  `configurations/performance/logstor_latency_target/w1.yaml` ... `w5.yaml` with
  `configurations/performance/logstor_latency_target/lsm.yaml`, and set the ladder per run.

## Verification
- [ ] The table schema of each run shows a default LSM table (no `storage_engine`).
- [ ] Each step's achieved rate is within 2% of the offered rate.
- [ ] The report has C and T3/T1 (or "not reached" with the lowest P99) for all 5 workloads,
      next to the logstor values, each with an Argus link.
- [ ] `uv run sct.py pre-commit` passes.
