# gpu-cluster-triage

Operational CLI tool for GPU cluster infrastructure engineers to triage distributed training issues from logs.

## Operational Problems

1. **NCCL Watchdog-Timeout Stalled-Rank Correlation**: Multi-node training runs frequently stall when a collective operation (e.g., AllReduce) times out. Identifying which specific rank or node stalled first versus downstream waiting ranks requires correlating asynchronous watchdog timestamps across node logs.
2. **GPU Xid & ECC Drain-Requeue Triage**: Uncorrectable ECC errors and critical GPU Xid events require rapid triage to determine whether a node should be drained for hardware servicing or if the workload can safely requeue.

## Command Surface

### `nccl-watchdog` (Implemented)

Correlates NCCL collective watchdog timeout logs across ranks to pinpoint the stalled rank that failed to advance to the collective sequence reached by peers.

**Exact Invocation**:
```bash
# Analyze a combined multi-rank log file:
gpu-cluster-triage nccl-watchdog --log-file examples/synthetic_nccl_timeout.log

# Analyze a directory containing per-rank log files:
gpu-cluster-triage nccl-watchdog --log-file examples/synthetic_per_rank/
```

Synthetic test data is provided under `examples/` for verification.

### `xid-triage` (Planned)

- `gpu-cluster-triage xid-triage [--log-file PATH]`: Triage kernel dmesg and DCGM error events to make evidence-based node drain or job requeue recommendations.

## v0.1 Scope

- **Log-Based Analysis**: Operates strictly on provided log files and standard diagnostic outputs (dmesg, syslog, NCCL debug traces).
- **Evidence-Based Recommendations**: Generates structured, evidence-backed summaries for human operator decision-making.
- **Out of Scope**:
  - No live cluster access (no SSH, Slurm, Kubernetes, or fabric management daemon interaction).
  - No benchmark or hardware performance validation claims.
  - No proprietary cluster details, customer names, or employer-specific references.

## License

MIT License. See LICENSE for details.
