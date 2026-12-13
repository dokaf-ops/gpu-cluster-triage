# Evidence-Backed Operational Documentation

This directory houses operational documentation for `gpu-cluster-triage` derived directly from Derek Okafor's practitioner runbooks. Each operational step maps to automating Python code, CLI subcommands, synthetic example bundles, and automated unit/integration tests.

## Published Runbook Conversions

1. **[NCCL Collective Timeout Triage and Stalled-Rank Localization](nccl-collective-timeout-triage.md)**:
   - *Source Runbook*: *Diagnosing NCCL collective timeouts on a multi-node training cluster* / *NCCL timeout pattern on mixed-revision nodes*
   - *Automating Subcommand*: `gpu-cluster-triage nccl-watchdog`
   - *Core Function*: `gpu_cluster_triage.nccl_watchdog.analyze_stalled_ranks`
   - *Synthetic Example Bundle*: `examples/synthetic_nccl_timeout.log`, `examples/synthetic_per_rank/`
   - *Primary Test Suite*: `tests/test_nccl_watchdog.py`

2. **[GPU Failure Classification and Drain Decision Guide](xid-ecc-drain.md)**:
   - *Source Runbook*: *GPU Failure Classification and Drain Decision* / *Node drain and requeue checklist*
   - *Automating Subcommand*: `gpu-cluster-triage xid-triage`
   - *Core Function*: `gpu_cluster_triage.xid_classifier.parse_lines`
   - *Synthetic Example Bundle*: `examples/synthetic_xid_drain.log`, `examples/synthetic_xid_monitor.log`, `examples/synthetic_xid_requeue.log`
   - *Primary Test Suite*: `tests/test_xid_classifier.py`

## Truthfulness & Scope Principles

- **Evidence-Backed**: Every behavioral claim is directly verified by an automated test in `tests/` or demonstrable via an example in `examples/`.
- **Synthetic Examples**: All example logs are explicitly labeled synthetic and intended for automated testing.
- **Strict v0.1 Scope**: `gpu-cluster-triage` is an offline log parsing and correlation utility; it does not connect to live clusters, modify scheduler states, or make performance/benchmark claims.
