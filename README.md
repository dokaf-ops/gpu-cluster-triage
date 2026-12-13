# gpu-cluster-triage

Operational CLI tool for GPU cluster infrastructure engineers to triage distributed training issues from logs.

## Operational Problems

1. **NCCL Watchdog-Timeout Stalled-Rank Correlation**: Multi-node training runs frequently stall when a collective operation (e.g., AllReduce) times out. Identifying which specific rank or node stalled first versus downstream waiting ranks requires correlating asynchronous watchdog timestamps across node logs.
2. **GPU Xid & ECC Drain-Requeue Triage**: Uncorrectable ECC errors and critical GPU Xid events require rapid triage to determine whether a node should be drained for hardware servicing or if the workload can safely requeue.

## Command Surface

### `nccl-watchdog`

Correlates NCCL collective watchdog timeout logs across ranks to pinpoint the stalled rank that failed to advance to the collective sequence reached by peers.

**Exact Invocation**:
```bash
# Analyze a combined multi-rank log file:
gpu-cluster-triage nccl-watchdog --log-file examples/synthetic_nccl_timeout.log

# Analyze a directory containing per-rank log files:
gpu-cluster-triage nccl-watchdog --log-file examples/synthetic_per_rank/
```

Synthetic test data is provided under `examples/` for verification.

### `xid-triage`

Triages GPU kernel dmesg, system logs, nvidia-smi error counters, and DCGM diagnostic reports to generate evidence-backed drain, monitor, or validate-then-requeue recommendations.

- **DRAIN_IMMEDIATELY**: Triggered by fatal Xid events (e.g. 79, 48, 95, 63, 64), uncorrectable ECC errors (DBE/uncontained), or failed page retirements during active workloads.
- **MONITOR**: Triggered by isolated correctable ECC events (SBE, Xid 92/94) with functional dynamic page retirement / row remapping.
- **VALIDATE_THEN_REQUEUE**: Triggered when logs establish both a clean GPU reset and passed post-reset diagnostic validation (e.g., DCGM Level 3 / memory burn-in pass).
- **INSUFFICIENT_EVIDENCE**: Produced explicitly whenever evidence is missing, partial, or ambiguous (e.g., reset without diagnostic pass, non-fatal unknown Xids). Never guesses.

**Exact Invocations**:
```bash
# Clear drain case (fatal Xid 48/95 and uncorrectable double-bit ECC):
gpu-cluster-triage xid-triage --log-file examples/synthetic_xid_drain.log

# Monitor case (correctable single-bit ECC with successful page retirement):
gpu-cluster-triage xid-triage --log-file examples/synthetic_xid_monitor.log

# Validate-then-requeue case (successful GPU reset and passed DCGM Level 3 diagnostics):
gpu-cluster-triage xid-triage --log-file examples/synthetic_xid_requeue.log

# Positional file syntax:
gpu-cluster-triage xid-triage examples/synthetic_xid_drain.log
```

## Evidence-Backed Documentation & Runbook Guides

Operational runbooks from Derek Okafor's cluster operations practice have been converted into evidence-backed documentation living in [`docs/`](docs/):

- **[NCCL Collective Timeout Triage and Stalled-Rank Localization](docs/nccl-collective-timeout-triage.md)**:
  Detailed mapping from the collective hang runbook to `gpu_cluster_triage.nccl_watchdog` functions, conviction logic, and synthetic example bundles.
- **[GPU Failure Classification and Drain Decision Guide](docs/xid-ecc-drain.md)**:
  Detailed mapping from the Xid/ECC drain runbook to `gpu_cluster_triage.xid_classifier` recommendation logic, post-reset DCGM validation, and synthetic test scenarios.
- **[Documentation Overview](docs/README.md)**:
  Architecture and evidence-backed testing standards for the v0.1 release.

## Synthetic Example Bundles

All example bundles in `examples/` contain **strictly synthetic test data** created solely for automated testing and CLI demonstration. They do not originate from or validate against any real production cluster, vendor, employer, or customer.

## v0.1 Scope & Boundaries

- **Log-Based Analysis**: Operates strictly on provided log files and standard diagnostic outputs (dmesg, syslog, NCCL debug traces, DCGM).
- **Evidence-Based Recommendations**: Generates structured, evidence-backed summaries for human operator decision-making citing exact log lines.
- **Standard Library Only**: Core triage algorithms and parsers require only the Python standard library.
- **Out of Scope**:
  - No live cluster access (no SSH, Slurm, Kubernetes, or fabric management daemon interaction).
  - No benchmark or hardware performance validation claims.
  - No proprietary cluster details, customer names, or employer-specific references.

## License

MIT License. See LICENSE for details.
