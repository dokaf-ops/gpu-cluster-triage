# Synthetic Example Log Bundles

**TRUTHFULNESS NOTICE**:
All files in this directory contain **synthetic test data** invented strictly for testing the `gpu-cluster-triage` tool.
- These logs do not originate from, represent, or validate against any real production cluster, hardware vendor, employer, or customer.
- Node names, IP addresses, and process IDs are artificial.

## Included Bundles

1. `synthetic_nccl_timeout.log`:
   - A single combined log simulating a 4-rank distributed training job.
   - Ranks 0, 1, and 2 complete collective sequence 124 and advance to collective sequence 125 (`ALLREDUCE`).
   - Rank 3 stalls on collective sequence 124 due to an artificial slow operation and never arrives at sequence 125.
   - After 180 seconds, PyTorch's `ProcessGroupNCCL` watchdog fires on ranks 0, 1, and 2 timing out on sequence 125.

2. `synthetic_per_rank/`:
   - The same synthetic scenario split across individual per-rank log files:
     - `rank_0.log`
     - `rank_1.log`
     - `rank_2.log`
     - `rank_3.log`

## Running Triage on the Example

Combined log invocation:
```bash
gpu-cluster-triage nccl-watchdog --log-file examples/synthetic_nccl_timeout.log
```

Per-rank directory invocation:
```bash
gpu-cluster-triage nccl-watchdog --log-file examples/synthetic_per_rank/
```
