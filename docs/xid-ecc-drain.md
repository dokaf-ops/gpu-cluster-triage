# GPU Failure Classification and Drain Decision Guide

Evidence-backed documentation and operational triage workflow derived from Derek Okafor's practitioner runbook (*GPU Failure Classification and Drain Decision* / *Node drain and requeue checklist*).

## Problem Overview

During multi-node GPU training, cluster orchestrators and monitoring agents frequently alert on hardware anomalies. Operators face a high-stakes decision:
1. If an uncorrectable hardware fault is ignored, running jobs encounter fatal crashes, corrupted checkpoints, or cascading NCCL hangs.
2. If nodes with benign, correctable errors are aggressively cordoned, cluster capacity is needlessly depleted.
3. If degraded nodes are returned to the scheduler without rigorous post-reset validation, subsequent training jobs fail immediately.

This guide maps Derek Okafor's manual triage procedures to automated analysis provided by `gpu-cluster-triage` via the `xid-triage` subcommand.

---

## Operational Triage Workflow & Code Automation

| Runbook Phase | Manual Operational Procedure | Automating Code / Function | CLI Subcommand | Synthetic Example Bundle |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1: Drain Evaluation** | Scan `dmesg`, `syslog`, and driver alerts for fatal Xids (79, 48, 95, 62, 63, 64, MMU faults) and uncorrectable double-bit ECC (DBE) errors. | `gpu_cluster_triage.xid_classifier.parse_lines`<br>`gpu_cluster_triage.xid_classifier.parse_files`<br>Outputs `TriageRecommendation.DRAIN_IMMEDIATELY` | `gpu-cluster-triage xid-triage --log-file PATH` | `examples/synthetic_xid_drain.log` |
| **Phase 2: Correctable Error Monitoring** | Evaluate single-bit ECC (SBE) rates and confirm successful dynamic page retirement or row remapping. | `parse_lines`<br>Outputs `TriageRecommendation.MONITOR` | `gpu-cluster-triage xid-triage --log-file PATH` | `examples/synthetic_xid_monitor.log` |
| **Phase 3: Post-Reset Requeue Validation** | Verify clean GPU reset (`nvidia-smi --gpu-reset`) AND passed Level 3 DCGM diagnostic stress pass before returning to pool. | `parse_lines`<br>Outputs `TriageRecommendation.VALIDATE_THEN_REQUEUE` | `gpu-cluster-triage xid-triage --log-file PATH` | `examples/synthetic_xid_requeue.log` |
| **Phase 4: Ambiguous / Incomplete Evidence** | Reject unvalidated requeues (e.g. reset completed without diagnostic pass) or non-fatal unclassified events. | `parse_lines`<br>Outputs `TriageRecommendation.INSUFFICIENT_EVIDENCE` | `gpu-cluster-triage xid-triage --log-file PATH` | Handled deterministically |
| **Phase 5: Orchestrator Execution** | Issue `scontrol update nodename=... state=DRAIN` or `state=RESUME`. | *Out of Scope for v0.1* (offline CLI emits command action items for operator execution) | Output in CLI report action items | N/A |

---

## Detailed Step-by-Step Mapping

### Step 1: Drain Evaluation (Pulling from the Pool)

**Operational Context**:
A node is cordoned and drained immediately if an uncorrectable double-bit ECC error is logged, volatile uncorrectable error counts increment during an active run, page retirement fails, or the GPU trips a fatal Xid event.

**Automating Code**:
- **Module**: `src/gpu_cluster_triage/xid_classifier.py`
- **Functions**: `parse_files(paths: Sequence[str | Path]) -> XidTriageResult`, `parse_lines(lines: Sequence[str]) -> XidTriageResult`
- **Detection Rules**:
  - Fatal Xids: 79 (GPU fallen off bus), 48 (Double-bit ECC), 95 (Uncontained ECC), 63 (Row remapping failed), 64 (Page retirement failed), MMU faults (31, 43, 45), 62 (Internal microcode fault).
  - Uncorrectable ECC: Pattern matching uncorrectable double-bit errors, volatile uncorrectable counts $\ge 1$, or uncontained ECC errors.
  - Page Retirement / Row Remap Failure: Detects "retirement table full", "Dynamic page retirement failed", or row remap failures.
- **Recommendation**: `TriageRecommendation.DRAIN_IMMEDIATELY`
- **Action Items Emitted**: Cordon node in Slurm/Kubernetes, evacuate active ranks, initiate out-of-band diagnostics, and route to RMA if hardware failure persists.

**Synthetic Example Verification**:
- File: `examples/synthetic_xid_drain.log`
- Content: Synthetic kernel log demonstrating Xid 48, Xid 95, and Xid 64 (page retirement table full) on `PCI:0000:07:00.0`.
- *Notice: All example bundles are purely synthetic test logs created for automated testing and contain no production cluster data.*

**CLI Invocation**:
```bash
gpu-cluster-triage xid-triage --log-file examples/synthetic_xid_drain.log
```

**Backing Tests**:
- `tests/test_xid_classifier.py::test_clear_drain_fatal_xid_48_double_bit`
- `tests/test_xid_classifier.py::test_clear_drain_gpu_fallen_off_bus_xid_79`
- `tests/test_xid_classifier.py::test_clear_drain_failed_page_retirement_xid_64`
- `tests/test_xid_classifier.py::test_clear_drain_failed_row_remap_xid_63`
- `tests/test_xid_classifier.py::test_clear_drain_uncontained_ecc_xid_95`
- `tests/test_xid_classifier.py::test_synthetic_example_bundle_drain`
- `tests/test_cli.py::TestCLI::test_xid_triage_drain_example`

---

### Step 2: Monitoring Correctable Errors

**Operational Context**:
Single-bit ECC errors (SBE) are expected over large GPU deployments. If dynamic page retirement or row remapping successfully quarantines the flawed memory cell and error counts remain contained, draining the node is counterproductive.

**Automating Code**:
- **Functions**: `parse_lines`, `parse_files`
- **Detection Rules**:
  - Correctable single-bit ECC events (e.g., Xid 92, Xid 94, "Single Bit ECC error detected").
  - Confirmed page retirement success ("successfully retired", "Page retirement successful").
  - Absence of uncorrectable errors, failed retirement, or fatal Xids.
- **Recommendation**: `TriageRecommendation.MONITOR`
- **Action Items Emitted**: Keep node in scheduler pool, log retired memory page address, and monitor error accumulation rate.

**Synthetic Example Verification**:
- File: `examples/synthetic_xid_monitor.log`
- Content: Synthetic log demonstrating Xid 92 and Xid 94 with confirmed dynamic page retirement of address `0x00000005a0340000`.

**CLI Invocation**:
```bash
gpu-cluster-triage xid-triage --log-file examples/synthetic_xid_monitor.log
```

**Backing Tests**:
- `tests/test_xid_classifier.py::test_monitor_single_bit_ecc_with_page_retirement`
- `tests/test_xid_classifier.py::test_synthetic_example_bundle_monitor`
- `tests/test_cli.py::TestCLI::test_xid_triage_monitor_example`

---

### Step 3: Post-Reset Diagnostic Validation & Safe Requeue

**Operational Context**:
Before returning a previously drained node to the active scheduler pool, the decisive signal is post-reset memory and bus integrity under diagnostic load. The node must cleanly reset AND pass a DCGM Level 3 diagnostic pass with zero uncorrectable errors.

**Automating Code**:
- **Functions**: `parse_lines`, `parse_files`
- **Detection Rules**:
  - GPU reset success: Matches `nvidia-smi --gpu-reset` completion or `GPU ... reset completed successfully`.
  - Diagnostic pass: Matches `DCGM diagnostic: Passed (level 3...)` or `All diagnostic tests passed. No errors found`.
  - Both criteria must be satisfied simultaneously without subsequent fatal error logs.
- **Recommendation**: `TriageRecommendation.VALIDATE_THEN_REQUEUE`
- **Action Items Emitted**: Uncordon node in scheduler (`scontrol update nodename=... state=RESUME`), re-enable job queueing, and track first post-requeue workload.

**Synthetic Example Verification**:
- File: `examples/synthetic_xid_requeue.log`
- Content: Synthetic log showing clean GPU reset across 8 devices followed by completed DCGM Level 3 diagnostic pass.

**CLI Invocation**:
```bash
gpu-cluster-triage xid-triage --log-file examples/synthetic_xid_requeue.log
```

**Backing Tests**:
- `tests/test_xid_classifier.py::test_validate_then_requeue_clean_reset_and_diag_pass`
- `tests/test_xid_classifier.py::test_synthetic_example_bundle_requeue`
- `tests/test_cli.py::TestCLI::test_xid_triage_requeue_example`

---

### Step 4: Insufficient Evidence Handling

**Operational Context**:
A GPU reset alone without stress testing is not proof of health. Similarly, logs containing non-fatal or ambiguous Xids without operational context must never trigger an automated unvalidated requeue.

**Automating Code**:
`xid_classifier.parse_lines` enforces strict validation boundaries:
1. **GPU reset without diagnostic pass**: If logs show a reset succeeded but lack a post-reset diagnostic pass, the recommendation is `INSUFFICIENT_EVIDENCE` explaining that stress validation is missing.
2. **Non-fatal unknown Xids**: Non-fatal driver events without memory error or bus drop context produce `INSUFFICIENT_EVIDENCE`.
3. **Empty or non-diagnostic logs**: Returns `INSUFFICIENT_EVIDENCE` without errors.

**Backing Tests**:
- `tests/test_xid_classifier.py::test_insufficient_evidence_reset_without_diagnostic_pass`
- `tests/test_xid_classifier.py::test_insufficient_evidence_unknown_xid_without_context`
- `tests/test_xid_classifier.py::test_insufficient_evidence_empty`
- `tests/test_xid_classifier.py::test_insufficient_evidence_garbage`
- `tests/test_xid_classifier.py::test_parse_files_nonexistent_and_empty`

---

## Scope Boundaries for v0.1

The following actions described in Derek's operational runbooks are **explicitly out of scope** for `gpu-cluster-triage` v0.1:

1. **Direct Hardware Execution**:
   - The CLI does not execute `nvidia-smi --gpu-reset` or invoke `dcgmi diag -r 3`. It parses output logs generated by these tools.
2. **Scheduler Automation**:
   - The CLI does not call Slurm `scontrol` or Kubernetes APIs directly. It outputs exact command templates for human operators to execute safely.
3. **Hardware Replacements / RMA**:
   - Physical field replaceable unit (FRU) swaps, POST burn-in runs, and vendor support tickets remain manual infrastructure operations.
