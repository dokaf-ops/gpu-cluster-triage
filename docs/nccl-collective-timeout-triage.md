# NCCL Collective Timeout Triage and Stalled-Rank Localization

Evidence-backed documentation and operational guide derived from Derek Okafor's practitioner runbook (*Diagnosing NCCL collective timeouts on a multi-node training cluster* / *NCCL timeout pattern on mixed-revision nodes*).

## Problem Overview

In large distributed training runs, collective operations (e.g., `AllReduce`, `AllGather`, `ReduceScatter`) require all participating ranks across every node to synchronize at the collective barrier. When a single rank stalls—due to an unhandled host deadlock, straggling kernel, or communication hiccup—it does not post work to its ring queue.

Because NCCL collective progress is interdependent, healthy peer ranks continue waiting until their internal watchdog timer (e.g., PyTorch's `ProcessGroupNCCL` timeout) expires. Consequently, healthy ranks log watchdog timeout errors first, creating misleading log trails that often cause operators to misidentify healthy nodes as the culprit.

## Operational Workflow & Code Automation

The operational triage workflow is automated by `gpu-cluster-triage` via the `nccl-watchdog` subcommand.

| Operational Triage Phase | Manual Runbook Procedure | Automating Code / Function | CLI Subcommand | Synthetic Example Bundle |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1: Log Ingestion & Sequence Parsing** | Collect multi-rank training logs (`NCCL_DEBUG=INFO`) or per-rank stdout files; extract collective sequence numbers and op types. | `gpu_cluster_triage.nccl_watchdog.parse_files`<br>`gpu_cluster_triage.nccl_watchdog.parse_log_lines`<br>`gpu_cluster_triage.nccl_watchdog.extract_rank`<br>`gpu_cluster_triage.nccl_watchdog.extract_sequence`<br>`gpu_cluster_triage.nccl_watchdog.extract_op` | `gpu-cluster-triage nccl-watchdog --log-file PATH` | `examples/synthetic_nccl_timeout.log`<br>`examples/synthetic_per_rank/` |
| **Phase 2: Stalled-Rank Localization & Conviction** | Correlate collective sequence numbers across ranks. Identify ranks stuck at sequence $N-1$ while peers advanced to $N$ and timed out. | `gpu_cluster_triage.nccl_watchdog.analyze_stalled_ranks` returning `TriageResult` | `gpu-cluster-triage nccl-watchdog --log-file PATH` | `examples/synthetic_nccl_timeout.log`<br>`examples/synthetic_per_rank/` |
| **Phase 3: Handling Ambiguity / Insufficient Data** | Check if evidence is incomplete (single rank log, identical sequences, missing sequence tokens) before taking actions. | `analyze_stalled_ranks` (evaluates `is_conclusive` and sets `status="INSUFFICIENT_EVIDENCE"`) | `gpu-cluster-triage nccl-watchdog --log-file PATH` | Handled deterministically in parser logic |
| **Phase 4: Post-Conviction Root Cause Isolation** | Investigate host process state, CPU data loader stalls, thermal throttle reasons, and interconnect fabric health on the convicted host. | *Out of Scope for v0.1* (offline log analysis only) | N/A (Manual operator runbook step) | N/A |

---

## Detailed Step-by-Step Mapping

### Step 1: Log Collection and Progress Extraction

**Operational Context**:
Operators capture training output containing PyTorch `ProcessGroupNCCL` watchdog errors or NCCL debug logging (`NCCL_DEBUG=INFO`, `NCCL_DEBUG_SUBSYS=INIT,COLL,ENV`).

**Automating Code**:
- **Module**: `src/gpu_cluster_triage/nccl_watchdog.py`
- **Functions**:
  - `parse_files(paths: Sequence[str | Path]) -> Dict[int, RankRecord]`
  - `parse_log_lines(lines: Iterable[str], default_rank: Optional[int] = None) -> Dict[int, RankRecord]`
  - `extract_rank(line: str, default_rank: Optional[int] = None) -> Optional[int]`
  - `extract_sequence(line: str) -> Optional[int]`
  - `extract_op(line: str) -> Optional[str]`
- **Data Structure**: `RankRecord` records per-rank state: `rank`, `max_sequence`, `completed_sequences`, `operations`, and `timeout_lines`.

**Synthetic Example Verification**:
The repository includes a synthetic 4-rank scenario in two formats:
- `examples/synthetic_nccl_timeout.log` (combined multi-rank log)
- `examples/synthetic_per_rank/` (split across `rank_0.log`, `rank_1.log`, `rank_2.log`, `rank_3.log`)

*Notice: All example bundles are purely synthetic test logs created for automated testing and contain no production cluster data.*

**CLI Invocation**:
```bash
# Combined log:
gpu-cluster-triage nccl-watchdog --log-file examples/synthetic_nccl_timeout.log

# Directory of per-rank logs:
gpu-cluster-triage nccl-watchdog --log-file examples/synthetic_per_rank/
```

**Backing Tests**:
- `tests/test_nccl_watchdog.py::test_extract_rank`
- `tests/test_nccl_watchdog.py::test_extract_rank_from_filename`
- `tests/test_nccl_watchdog.py::test_extract_sequence_and_op`
- `tests/test_cli.py::TestCLI::test_nccl_watchdog_with_example_bundle`

---

### Step 2: Rank Progress Correlation & Culprit Conviction

**Operational Context**:
Rather than convicting the node that logged the watchdog timeout first, the operator isolates the rank that failed to arrive at the target collective barrier.

**Automating Code**:
- **Function**: `analyze_stalled_ranks(rank_records: Dict[int, RankRecord]) -> TriageResult`
- **Logic**:
  1. Computes `target_sequence = max(r.max_sequence for r in rank_records.values())`.
  2. Identifies `advanced_ranks`: all ranks that reached `target_sequence`.
  3. Identifies `stalled_ranks`: ranks whose `max_sequence < target_sequence`.
  4. Confirms that at least one advanced rank reported an explicit watchdog timeout.
  5. If stalled ranks exist and timed-out peers are confirmed, marks `status="CONVICTED"`, `is_conclusive=True`, and populates `conviction_evidence` with the exact log line citations.

**Report Output Example (Synthetic Test Data)**:
```text
NCCL Watchdog Triage Report
===========================
Status: CONVICTED
Stalled Rank(s): [3]
Target Collective Sequence: 125
Stalled Sequence: 124

Rank Progress Summary:
  - Rank 0: max_sequence=125 (advanced)
  - Rank 1: max_sequence=125 (advanced)
  - Rank 2: max_sequence=125 (advanced)
  - Rank 3: max_sequence=124 (STALLED)

Conviction Evidence:
  [Stalled Rank 3] stuck at seq 124: [2026-12-12 10:14:32] [Rank 3] Collective sequence: 124 Op: ALLREDUCE status: started
  [Advanced Rank 0] timeout at seq 125: [2026-12-12 10:17:36] [Rank 0] [E ProcessGroupNCCL.cpp:830] [Rank 0] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=125, OpType=ALLREDUCE, NumelIn=67108864, Timeout(ms)=180000) ran for 180002 milliseconds before timing out.
  ...
Summary: Rank 3 failed to arrive at collective sequence 125; remained stalled on preceding sequence 124 while peers (Rank 0, Rank 1, Rank 2) advanced and timed out.
```

**Backing Tests**:
- `tests/test_nccl_watchdog.py::test_conviction_case_single_stalled_rank`
- `tests/test_nccl_watchdog.py::test_conviction_case_multiple_stalled_ranks`
- `tests/test_nccl_watchdog.py::test_conviction_case_per_rank_files`

---

### Step 3: Insufficient Evidence Handling

**Operational Context**:
If log evidence is incomplete, automated triage must never guess or falsely convict a healthy rank.

**Automating Code**:
`analyze_stalled_ranks` handles edge cases by setting `status="INSUFFICIENT_EVIDENCE"` and `is_conclusive=False`:
1. **Single rank available**: Cannot determine peer progress without logs from at least two ranks.
2. **All ranks at same sequence**: All ranks reached sequence $N$; indicates a uniform hang or barrier deadlock rather than an identifiable straggler rank.
3. **No sequence numbers found**: Logs mention ranks or timeouts but lack sequence progression tokens.
4. **Empty or corrupted log content**: Returns `INSUFFICIENT_EVIDENCE` gracefully without unhandled exceptions.

**Backing Tests**:
- `tests/test_nccl_watchdog.py::test_insufficient_evidence_single_rank`
- `tests/test_nccl_watchdog.py::test_insufficient_evidence_all_ranks_at_same_sequence`
- `tests/test_nccl_watchdog.py::test_insufficient_evidence_no_sequence_numbers`
- `tests/test_nccl_watchdog.py::test_malformed_input_empty`
- `tests/test_nccl_watchdog.py::test_malformed_input_garbage_lines`
- `tests/test_nccl_watchdog.py::test_malformed_input_nonexistent_path`

---

## Scope Boundaries for v0.1

The following investigation steps described in Derek's manual runbooks are **explicitly out of scope** for `gpu-cluster-triage` v0.1:

1. **Host-Side Execution Stalls**:
   - Inspecting thread states, CPU utilization, PyTorch DataLoader bottlenecks, or host memory thrashing via OS counters.
2. **Hardware & Thermal Telemetry**:
   - Querying live IPMI sensor logs or NVML clock throttling states.
3. **Interconnect & Fabric Health**:
   - Querying InfiniBand / RoCE switch port counters for packet discards, symbol errors, or link flap counters.
   - Diagnosing PCIe bus width degradation on live buses.
4. **Live Cluster Actions**:
   - The CLI does not execute remote commands, does not connect via SSH, and does not alter Slurm or Kubernetes cluster state.

Operators should proceed with manual host and fabric inspections as described in the runbook once `gpu-cluster-triage` has convicted the culprit rank.
