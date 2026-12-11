# Mini-Plan: Logstor Throughput at a 3 ms and a 1 ms P99, and LSM Latency at the Same Rates

**Date:** 2026-12-11
**Estimated LOC:** ~300 (configs only)
**Related PR:** #16837 (dependency), Jira: SCYLLADB-5760 (epic)

## Problem
The engine comparison (artifact "Logstor vs LSM Engine Comparison", sessions 2026-11-29 and
2026-11-30) measured logstor and LSM on a 2-shard slice of one node, at RF 1, at 0.7 x the
ceiling of each engine. It does not answer the product question: on a real cluster, how much
throughput does logstor keep while the P99 latency stays at or under 3 ms (the product target)
and at or under 1 ms, and what latency does LSM give at that same throughput.

## Approach
Scope: 5 workloads x 2 latency targets on logstor, then the same 5 workloads on LSM at the
rates that logstor reached. No new test code; configs and Jenkins runs only.

Flow for one workload:
`populate -> conditioning (PR #16837) -> unthrottled step (ceiling C) -> throttled ladder
derived from C -> pick T3 and T1 -> LSM run at T3 and T1 -> report`

**Cluster (same for both engines)**
- 4 x i4i.4xlarge, RF 2, 2 simulated racks, 1 loader c6i.16xlarge (topology of
  `enable_logstor.yaml`).
- 1000 connections per shard on the client side (see Open decisions, item 1).
- The same Scylla build on both engines. The logstor-only options apply only to the logstor run.

**The 5 workloads (W1-W5 of the artifact)**

| Id | Read : write | Key draw | SCT test |
|----|--------------|----------|----------|
| W1 | 95 : 5 | uniform | `test_mixed_gradual_increase_load` |
| W2 | 50 : 50 | uniform | `test_mixed_gradual_increase_load` |
| W3 | 0 : 100 | uniform overwrites | `test_mixed_gradual_increase_load` (writes only) |
| W4 | 95 : 5 | hot set: 90% of ops on 5% of keys | `test_mixed_gradual_increase_load` |
| W5 | 50 : 50 | the same hot set | `test_mixed_gradual_increase_load` |

The hot set maps to `latte_cs_alike_hotspot.rn` with `hotset_items` = 5% of `row_count` and
`hotset_chance` = 90. The existing configs use 55% on 500k keys and a 70:30 mix, so they are
not reused as they are.

**Step 1: logstor ceiling (unthrottled).** One run per workload with a single unthrottled step
(a throttle step with no `rate`). This gives the ceiling C and the latency at the ceiling.
This is the "additional unthrottled load" of the task.

**Step 2: logstor ladder.** One run per workload with throttled steps at fixed fractions of C
(for example 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 of C), each step 15 minutes after the
conditioning step. If a crossing point falls between two steps, a third run adds 3-4 steps
inside that interval.

**Pass criterion for a step:** the achieved rate is within 2% of the offered rate, and the P99
of every operation type in the step (read and write, from the latte HDR histograms that SCT
reports to Argus) is at or under the target. T3 and T1 are the highest steps that pass for
3 ms and for 1 ms. If no step passes for 1 ms, the result is "not reached at or above
0.1 x C", with the latency of the lowest step.

**Step 3: LSM at the logstor rates.** For each workload, one LSM run with two throttled
steps: T3 and T1 from step 2 (same mix, same key draw, same connection count). The LSM
overlay removes the logstor options and leaves `storage_engine` empty, which creates a
default LSM table. Report P50, P99 and P99.9 of reads and writes for each step.

**Report.** One table per workload: C, T3, T1, the logstor P99 at T3 and T1, and the LSM
P50/P99/P99.9 at T3 and T1, with an Argus link per run. Post it as a Jira comment and in the
comparison artifact (on request).

## Decisions (confirmed 2026-12-11)
1. **"1000 connections per shard"** is literal: latte `--connections` counts connections per
   Scylla shard (checked on `scylladb/latte:0.54.0-scylladb`), so each command opens about
   60k connections. The commands widen latte's shard-aware port range to 1024..65535, because
   the default range has about 16k ports. The latte image has a soft limit of 1024 open
   files, which stopped a local smoke test at ~1013 connections; the latte container now
   starts with `--ulimit nofile=262144:262144` (as the cql-stress container already does),
   and the smoke test then reached 1000 connections on each shard.
2. **One latte command per workload** with weighted functions (for example
   `read:95,write:5`), so the read:write ratio holds at every rate, the unthrottled step
   included. The cost is one consistency level for both operations: ONE (the existing logstor
   jobs write at QUORUM and read at ONE).
6. **Build.** Michael's logstor fix build (c4a396b4d2), which keeps a cached key cached when a
   write overwrites it; on master the conditioning step would evict the W4/W5 hot set.
3. **Which latency.** P99 of reads and of writes, each at or under the target. The fix
   session measured a logstor write P50 of 1.3-2.2 ms with
   `logstor_write_buffer_sync_period_in_us: 1000`, so the runs use the build's default sync
   period, and the report records the value and the build.
4. **Row shape and data size.** The SCT shape (10 x 200 B, 500M keys, pool utilization ~44%)
   instead of the artifact's 1000 B values.
5. **Cache.** As in PR #16837: uniform reads use BYPASS CACHE, hot-set reads keep the cache
   (with a warmup of the 25M hot keys).

## Dependencies
- PR #16837 (conditioning step, a separate start cycle per command, `bypass_cache`, the
  1 ms I/O latency goal). Upstream master does not have it yet; branch from it or wait for
  the merge.

## Files to Modify
- `sdcm/stress/latte_thread.py` -- start the latte container with a 262144 open-file limit.
- `configurations/performance/logstor_latency_target/base.yaml` (new) -- populate, schema,
  latency decorator limits off for every mixed step, the config stacks and the method.
- `configurations/performance/logstor_latency_target/w1.yaml` ... `w5.yaml` (new) -- one
  workload per file: conditioning step, one unthrottled step by default, the weighted latte
  command with the W1-W5 mix and key draw, 1000 connections per shard. The ladder run
  replaces the unthrottled step.
- `configurations/performance/logstor_latency_target/lsm.yaml` (new) -- the topology and the
  Seastar flags of `enable_logstor.yaml`, and an empty `storage_engine`. The LSM stack leaves
  out `enable_logstor.yaml`, so that file does not change.
- No new jenkinsfiles: the runs use the existing logstor_uniform job and pass `test_config`
  and `sub_tests` (`test_mixed_gradual_increase_load` for all five) at trigger time.

## Verification
- [ ] `uv run sct.py lint-pipelines -i logstor_` validates the configs, and `uv run sct.py conf` renders each new stack (logstor and LSM) with no error.
- [ ] The rendered stress commands of each workload have the W1-W5 ratios, the hot-set
      parameters and the connection setting, with no `$` placeholder left.
- [ ] In the first run, Scylla's per-shard connection count metric
      (`scylla_transport_current_connections`) matches the intended connections per shard.
- [ ] In the unthrottled step, the loader CPU is below ~80%; otherwise C is the loader's
      ceiling and the step needs a second loader.
- [ ] Each step's achieved rate is within 2% of the offered rate; any step that is not is
      marked as not passing.
- [ ] Report table has C, T3 and T1 for all 5 workloads on logstor and the LSM latencies at
      T3 and T1, each with an Argus link.
- [ ] `uv run sct.py pre-commit` passes.
