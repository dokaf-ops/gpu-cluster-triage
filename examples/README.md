# Synthetic Example Log Bundles

**TRUTHFULNESS NOTICE**:
All files in this directory contain **synthetic test data** invented strictly for testing the `gpu-cluster-triage` tool.
- These logs do not originate from, represent, or validate against any real production cluster, hardware vendor, employer, or customer.
- Node names, IP addresses, and process IDs are artificial.

## Included Bundles

### NCCL Watchdog Scenarios
1. `synthetic_nccl_timeout.log`:
   - A single combined log simulating a 4-rank distributed training job.
   - Ranks 0, 1, and 2 complete collective sequence 124 and advance to collective sequence 125 (`ALLREDUCE`).
   - Rank 3 stalls on collective sequence 124 due to an artificial slow operation and never arrives at sequence 125.
   - After 180 seconds, PyTorch's `ProcessGroupNCCL` watchdog fires on ranks 0, 1, and 2 timing out on sequence 125.

2. `synthetic_per_rank/`:
   - The same synthetic scenario split across individual per-rank log files (`rank_0.log` through `rank_3.log`).

### Xid / ECC Node Failure Scenarios
3. `synthetic_xid_drain.log`:
   - Simulates an uncontained double-bit ECC error (Xid 48, Xid 95) during distributed training.
   - Dynamic page retirement fails due to full retirement table (Xid 64).
   - Triage outcome: `DRAIN_IMMEDIATELY` citing the fatal Xid lines and uncorrectable ECC telemetry.

4. `synthetic_xid_monitor.log`:
   - Simulates a contained correctable single-bit ECC error (Xid 92, Xid 94).
   - Dynamic page retirement successfully retires the affected memory page.
   - Triage outcome: `MONITOR` citing correctable ECC counters and successful retirement.

5. `synthetic_xid_requeue.log`:
   - Simulates post-incident recovery: clean GPU reset succeeded on all devices.
   - Comprehensive DCGM Level 3 burn-in and memory diagnostics passed with zero uncorrectable errors.
   - Triage outcome: `VALIDATE_THEN_REQUEUE` citing reset completion and diagnostic pass lines.

## Running Triage on the Examples

NCCL watchdog triage:
```bash
gpu-cluster-triage nccl-watchdog --log-file examples/synthetic_nccl_timeout.log
gpu-cluster-triage nccl-watchdog --log-file examples/synthetic_per_rank/
```

Xid/ECC failure triage:
```bash
gpu-cluster-triage xid-triage --log-file examples/synthetic_xid_drain.log
gpu-cluster-triage xid-triage --log-file examples/synthetic_xid_monitor.log
gpu-cluster-triage xid-triage --log-file examples/synthetic_xid_requeue.log
```
