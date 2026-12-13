"""GPU Xid and ECC failure classifier for node drain and requeue recommendations.

Parses kernel dmesg, system logs, nvidia-smi, and DCGM outputs to classify
GPU hardware failures, ECC events, page retirement/row-remap telemetry,
and post-reset diagnostic validations. Produces evidence-backed drain,
monitor, or validate-then-requeue recommendations following operational runbooks.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


class TriageRecommendation(str, Enum):
    DRAIN_IMMEDIATELY = "DRAIN_IMMEDIATELY"
    MONITOR = "MONITOR"
    VALIDATE_THEN_REQUEUE = "VALIDATE_THEN_REQUEUE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


FATAL_XIDS: Set[int] = {
    31,  # GPU MMU Page Fault
    32,  # PBDMA Corrupt Pushbuffer
    43,  # GPU stopped processing
    45,  # Preemptive cleanup / engine reset failed
    48,  # Double Bit ECC Error
    62,  # Internal micro-controller error
    63,  # Row Remapping failed
    64,  # Page Retirement failed
    79,  # GPU has fallen off the bus
    93,  # NVLink fatal error
    95,  # Uncontained ECC error
}

MONITOR_XIDS: Set[int] = {
    92,  # High single-bit ECC error rate
    94,  # Contained ECC error
}

_XID_RE = [
    re.compile(
        r"(?:NVRM:\s*)?Xid\s*(?:\(PCI:([0-9a-fA-F:.]+)\))?\s*[:=]?\s*(\d+)(?:,\s*pid=\d+)?(?:,\s*(.*))?",
        re.IGNORECASE,
    ),
    re.compile(r"Xid\s*[:=]?\s*(\d+)", re.IGNORECASE),
    re.compile(r"XID\s+(\d+)", re.IGNORECASE),
]

_PCI_RE = re.compile(r"PCI:([0-9a-fA-F:.]+)", re.IGNORECASE)
_GPU_ID_RE = re.compile(r"(?:GPU|gpu)\s*[:= #]?\s*(\d+)", re.IGNORECASE)

_UNCORRECTABLE_ECC_RE = re.compile(
    r"(?:Double[\s-]Bit\s+ECC|DBE|Uncorrectable(?:\s+ECC)?(?:\s+Error)?|Uncontained\s+ECC|DCGM_FR_ECC_DBE)",
    re.IGNORECASE,
)

_UNCORRECTABLE_COUNTER_RE = re.compile(
    r"(?:Volatile|Aggregate)\s+Uncorrectable(?:\s+Errors)?\s*[:=]\s*([1-9]\d*)",
    re.IGNORECASE,
)

_CORRECTABLE_ECC_RE = re.compile(
    r"(?:Single[\s-]Bit\s+ECC|SBE|Correctable(?:\s+ECC)?(?:\s+Error)?|DCGM_FR_ECC_SBE|Contained\s+ECC)",
    re.IGNORECASE,
)

_CORRECTABLE_COUNTER_RE = re.compile(
    r"(?:Volatile|Aggregate)\s+Correctable(?:\s+Errors)?\s*[:=]\s*([1-9]\d*)",
    re.IGNORECASE,
)

_PAGE_RETIRE_SUCCESS_RE = re.compile(
    r"(?:page\s+(?:0x[0-9a-fA-F]+|\d+)\s+successfully\s+retired"
    r"|(?:dynamic\s+)?page\s+retirement\s+(?:successful|completed|succeeded)"
    r"|successfully\s+remapped\s+row"
    r"|row\s+remapping\s+(?:successful|completed|succeeded)"
    r"|row\s+remap\s+success"
    r"|retired\s+pages\s*[:=]?\s*\d+)",
    re.IGNORECASE,
)

_PAGE_RETIRE_FAIL_RE = re.compile(
    r"(?:page\s+retirement\s+failed"
    r"|row\s+remapping\s+failed"
    r"|failed\s+to\s+retire\s+page"
    r"|failed\s+to\s+remap\s+row"
    r"|retirement\s+table\s+full"
    r"|pending\s+page\s+retirement\s*[:=]\s*yes"
    r"|row\s+remap\s+pending\s+reboot\s*[:=]\s*yes)",
    re.IGNORECASE,
)

_RESET_SUCCESS_RE = re.compile(
    r"(?:GPU\s+reset\s+successful"
    r"|nvidia-smi\s+--gpu-reset.*(?:success|successful|complete)"
    r"|GPU\s+reset\s+finished\s+successfully"
    r"|GPU\s+reset\s+complete"
    r"|reset\s+completed\s+successfully)",
    re.IGNORECASE,
)

_RESET_FAIL_RE = re.compile(
    r"(?:GPU\s+reset\s+failed"
    r"|nvidia-smi\s+--gpu-reset.*(?:failed|error)"
    r"|reset\s+failed)",
    re.IGNORECASE,
)

_DIAG_PASS_RE = re.compile(
    r"(?:DCGM\s+diagnostic\s*[:=]?\s*pass(?:ed)?"
    r"|DCGM\s+Diagnostic\s+PASSED"
    r"|diagnostic\s+(?:level\s+\d+\s+)?pass(?:ed)?"
    r"|(?:burn-in|memory\s+test|field_diagnostic)\s*[:=]?\s*pass(?:ed)?"
    r"|Validation\s+test\s*[:=]?\s*pass(?:ed)?"
    r"|dcgmproftester\s*[:=]?\s*pass(?:ed)?"
    r"|All\s+diagnostic\s+tests\s+passed"
    r"|No\s+errors\s+found)",
    re.IGNORECASE,
)

_DIAG_FAIL_RE = re.compile(
    r"(?:DCGM\s+diagnostic\s*[:=]?\s*fail(?:ed)?"
    r"|DCGM\s+Diagnostic\s+FAILED"
    r"|diagnostic\s+(?:level\s+\d+\s+)?fail(?:ed)?"
    r"|(?:burn-in|memory\s+test|field_diagnostic)\s*[:=]?\s*fail(?:ed)?"
    r"|Validation\s+test\s*[:=]?\s*fail(?:ed)?"
    r"|dcgmproftester\s*[:=]?\s*fail(?:ed)?)",
    re.IGNORECASE,
)


@dataclass
class XidEvent:
    xid: int
    pci_bus: Optional[str] = None
    gpu_id: Optional[str] = None
    details: Optional[str] = None
    raw_line: str = ""
    is_fatal: bool = False


@dataclass
class XidTriageResult:
    recommendation: TriageRecommendation
    summary: str
    impacted_gpus: List[str] = field(default_factory=list)
    xid_events: List[int] = field(default_factory=list)
    has_uncorrectable_ecc: bool = False
    has_correctable_ecc: bool = False
    page_retirement_status: Optional[str] = None
    reset_status: Optional[str] = None
    diagnostic_status: Optional[str] = None
    evidence_lines: List[str] = field(default_factory=list)
    action_items: List[str] = field(default_factory=list)
    insufficient_reason: Optional[str] = None

    def formatted_report(self) -> str:
        lines = [
            "GPU Xid / ECC Node Failure Triage Report",
            "========================================",
            f"Recommendation: {self.recommendation.value}",
        ]
        if self.impacted_gpus:
            lines.append(f"Impacted GPU(s): {', '.join(self.impacted_gpus)}")
        if self.xid_events:
            lines.append(f"Detected Xid Event(s): {', '.join(str(x) for x in self.xid_events)}")
        if self.page_retirement_status:
            lines.append(f"Page Retirement / Row Remap: {self.page_retirement_status}")
        if self.reset_status:
            lines.append(f"GPU Reset Status: {self.reset_status}")
        if self.diagnostic_status:
            lines.append(f"Diagnostic Validation: {self.diagnostic_status}")

        lines.append("")
        lines.append(f"Summary: {self.summary}")

        if self.insufficient_reason:
            lines.append(f"Inconclusive Reason: {self.insufficient_reason}")

        if self.evidence_lines:
            lines.append("")
            lines.append("Cited Evidence Lines:")
            for ev in self.evidence_lines:
                lines.append(f"  - {ev}")

        if self.action_items:
            lines.append("")
            lines.append("Runbook Action Items:")
            for idx, act in enumerate(self.action_items, 1):
                lines.append(f"  {idx}. {act}")

        return chr(10).join(lines)


def parse_lines(lines: Sequence[str]) -> XidTriageResult:
    """Parse and classify lines from dmesg, syslog, nvidia-smi, or DCGM logs."""
    xid_objects: List[XidEvent] = []
    impacted_gpus: Set[str] = set()

    uncorrectable_evidence: List[str] = []
    correctable_evidence: List[str] = []
    fatal_xid_evidence: List[str] = []
    monitor_xid_evidence: List[str] = []
    other_xid_evidence: List[str] = []

    retire_fail_evidence: List[str] = []
    retire_success_evidence: List[str] = []

    reset_success_evidence: List[str] = []
    reset_fail_evidence: List[str] = []

    diag_pass_evidence: List[str] = []
    diag_fail_evidence: List[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        pci_match = _PCI_RE.search(stripped)
        pci_bus = pci_match.group(1) if pci_match else None
        if pci_bus:
            impacted_gpus.add(f"PCI:{pci_bus}")

        gpu_match = _GPU_ID_RE.search(stripped)
        gpu_id = gpu_match.group(1) if gpu_match else None
        if gpu_id and not pci_bus:
            impacted_gpus.add(f"GPU-{gpu_id}")

        for rx in _XID_RE:
            m = rx.search(stripped)
            if m:
                if len(m.groups()) >= 2 and m.group(2) is not None and m.group(2).isdigit():
                    pci = m.group(1) or pci_bus
                    xid_val = int(m.group(2))
                    details = m.group(3) if len(m.groups()) >= 3 else None
                elif m.group(1) is not None and m.group(1).isdigit():
                    pci = pci_bus
                    xid_val = int(m.group(1))
                    details = None
                else:
                    continue

                is_fatal = xid_val in FATAL_XIDS
                ev = XidEvent(
                    xid=xid_val,
                    pci_bus=pci,
                    gpu_id=gpu_id,
                    details=details,
                    raw_line=stripped,
                    is_fatal=is_fatal,
                )
                xid_objects.append(ev)
                if pci:
                    impacted_gpus.add(f"PCI:{pci}")

                if is_fatal:
                    fatal_xid_evidence.append(stripped)
                elif xid_val in MONITOR_XIDS:
                    monitor_xid_evidence.append(stripped)
                else:
                    other_xid_evidence.append(stripped)
                break

        if _UNCORRECTABLE_ECC_RE.search(stripped) or _UNCORRECTABLE_COUNTER_RE.search(stripped):
            uncorrectable_evidence.append(stripped)
        elif _CORRECTABLE_ECC_RE.search(stripped) or _CORRECTABLE_COUNTER_RE.search(stripped):
            correctable_evidence.append(stripped)

        if _PAGE_RETIRE_FAIL_RE.search(stripped):
            retire_fail_evidence.append(stripped)
        elif _PAGE_RETIRE_SUCCESS_RE.search(stripped):
            retire_success_evidence.append(stripped)

        if _RESET_SUCCESS_RE.search(stripped):
            reset_success_evidence.append(stripped)
        elif _RESET_FAIL_RE.search(stripped):
            reset_fail_evidence.append(stripped)

        if _DIAG_PASS_RE.search(stripped):
            diag_pass_evidence.append(stripped)
        elif _DIAG_FAIL_RE.search(stripped):
            diag_fail_evidence.append(stripped)

    all_xids = [ev.xid for ev in xid_objects]
    has_fatal_xid = len(fatal_xid_evidence) > 0
    has_uncorrectable = len(uncorrectable_evidence) > 0 or any(x in {48, 95} for x in all_xids)
    has_correctable = len(correctable_evidence) > 0 or any(x in {92, 94} for x in all_xids)

    page_retire_status: Optional[str] = None
    if retire_fail_evidence:
        page_retire_status = "FAILED"
    elif retire_success_evidence:
        page_retire_status = "SUCCESS"

    reset_status: Optional[str] = None
    if reset_fail_evidence:
        reset_status = "FAILED"
    elif reset_success_evidence:
        reset_status = "SUCCESS"

    diag_status: Optional[str] = None
    if diag_fail_evidence:
        diag_status = "FAILED"
    elif diag_pass_evidence:
        diag_status = "PASSED"

    impacted_gpus_list = sorted(impacted_gpus)

    total_signals = (
        len(xid_objects)
        + len(uncorrectable_evidence)
        + len(correctable_evidence)
        + len(retire_fail_evidence)
        + len(retire_success_evidence)
        + len(reset_success_evidence)
        + len(reset_fail_evidence)
        + len(diag_pass_evidence)
        + len(diag_fail_evidence)
    )

    if total_signals == 0:
        return XidTriageResult(
            recommendation=TriageRecommendation.INSUFFICIENT_EVIDENCE,
            summary="No GPU hardware, Xid, ECC, or diagnostic validation events detected in the input.",
            insufficient_reason="Input contains no recognized NVIDIA driver Xid errors, ECC counters, or DCGM test results.",
            action_items=[
                "Verify log source is NVIDIA kernel dmesg, /var/log/messages, or DCGM diagnostic output.",
                "Ensure target node has NVIDIA driver loaded and active GPU devices.",
            ],
        )

    # Decision Path 1: Post-Reset Validation & Diagnostic Pass -> Requeue
    if reset_status == "SUCCESS" and diag_status == "PASSED" and not diag_fail_evidence and not reset_fail_evidence:
        cited = []
        cited.extend(reset_success_evidence)
        cited.extend(diag_pass_evidence)
        if retire_success_evidence:
            cited.extend(retire_success_evidence)

        return XidTriageResult(
            recommendation=TriageRecommendation.VALIDATE_THEN_REQUEUE,
            summary=(
                "Node completed clean GPU reset and passed post-reset diagnostic validation "
                "(e.g., DCGM / memory burn-in). GPU state is verified clean and safe to requeue."
            ),
            impacted_gpus=impacted_gpus_list,
            xid_events=all_xids,
            has_uncorrectable_ecc=has_uncorrectable,
            has_correctable_ecc=has_correctable,
            page_retirement_status=page_retire_status,
            reset_status=reset_status,
            diagnostic_status=diag_status,
            evidence_lines=list(dict.fromkeys(cited)),
            action_items=[
                "Return node to active cluster scheduler pool (e.g. scontrol update nodename=... state=RESUME).",
                "Re-enable job queueing on this host.",
                "Monitor next scheduled job run for any recurring memory or thermal errors.",
            ],
        )

    # Decision Path 2: Fatal Xids, Uncorrectable ECC, Failed Retirement/Remap, or Failed Diagnostics -> Drain
    if has_fatal_xid or has_uncorrectable or page_retire_status == "FAILED" or diag_status == "FAILED" or reset_status == "FAILED":
        cited = []
        if fatal_xid_evidence:
            cited.extend(fatal_xid_evidence)
        if uncorrectable_evidence:
            cited.extend(uncorrectable_evidence)
        if retire_fail_evidence:
            cited.extend(retire_fail_evidence)
        if reset_fail_evidence:
            cited.extend(reset_fail_evidence)
        if diag_fail_evidence:
            cited.extend(diag_fail_evidence)

        reasons = []
        if has_fatal_xid:
            reasons.append(f"fatal Xid event(s) ({', '.join(str(x) for x in all_xids if x in FATAL_XIDS)})")
        if has_uncorrectable:
            reasons.append("uncorrectable ECC error (double-bit / uncontained)")
        if page_retire_status == "FAILED":
            reasons.append("page retirement / row remapping failure")
        if diag_status == "FAILED":
            reasons.append("diagnostic validation failure")
        if reset_status == "FAILED":
            reasons.append("GPU reset failure")

        reason_str = "; ".join(reasons)
        summary = (
            f"Active hardware fault detected: {reason_str}. "
            "Node must be drained immediately to protect active training jobs and prevent silent data corruption."
        )

        return XidTriageResult(
            recommendation=TriageRecommendation.DRAIN_IMMEDIATELY,
            summary=summary,
            impacted_gpus=impacted_gpus_list,
            xid_events=all_xids,
            has_uncorrectable_ecc=has_uncorrectable,
            has_correctable_ecc=has_correctable,
            page_retirement_status=page_retire_status,
            reset_status=reset_status,
            diagnostic_status=diag_status,
            evidence_lines=list(dict.fromkeys(cited)),
            action_items=[
                "Immediately drain node from scheduler (e.g. scontrol update nodename=... state=DRAIN reason='Xid/ECC hardware fault').",
                "Evacuate or terminate running distributed training ranks on this host.",
                "Perform secondary out-of-band diagnostic check (DCGM Level 3 burn-in).",
                "If uncorrectable errors persist or GPU drops from PCIe bus, dispatch hardware replacement / RMA.",
            ],
        )

    # Decision Path 3: Single / Correctable ECC with functional page retirement -> Monitor
    if has_correctable and not has_uncorrectable and not has_fatal_xid and page_retire_status != "FAILED":
        cited = []
        if correctable_evidence:
            cited.extend(correctable_evidence)
        if monitor_xid_evidence:
            cited.extend(monitor_xid_evidence)
        if retire_success_evidence:
            cited.extend(retire_success_evidence)

        summary = (
            "Isolated correctable ECC (single-bit) error detected. Page retirement and row-remap "
            "mechanisms are functional or within permissible thresholds. Node remains operational."
        )

        return XidTriageResult(
            recommendation=TriageRecommendation.MONITOR,
            summary=summary,
            impacted_gpus=impacted_gpus_list,
            xid_events=all_xids,
            has_uncorrectable_ecc=False,
            has_correctable_ecc=True,
            page_retirement_status=page_retire_status,
            reset_status=reset_status,
            diagnostic_status=diag_status,
            evidence_lines=list(dict.fromkeys(cited)),
            action_items=[
                "Maintain node in active cluster production pool.",
                "Track ECC single-bit error accumulation rate via DCGM telemetry.",
                "Set automated alert if correctable error count exceeds 24-hour rate limit or transitions to DBE.",
            ],
        )

    # Decision Path 4: Ambiguous / Inconclusive signals
    ambiguous_evidence = other_xid_evidence + reset_success_evidence + retire_success_evidence
    ambiguous_reasons = []
    if reset_status == "SUCCESS" and diag_status is None:
        ambiguous_reasons.append(
            "GPU reset was logged as successful, but no post-reset diagnostic pass (e.g. DCGM diag) was found to prove hardware health"
        )
    if other_xid_evidence and not fatal_xid_evidence and not monitor_xid_evidence:
        ambiguous_reasons.append(
            f"Observed Xid events ({', '.join(str(x) for x in all_xids)}) are non-standard or lack contextual error descriptions"
        )
    if not ambiguous_reasons:
        ambiguous_reasons.append("Log lines contain partial GPU telemetry but insufficient data to establish drain or requeue criteria")

    return XidTriageResult(
        recommendation=TriageRecommendation.INSUFFICIENT_EVIDENCE,
        summary="Inconclusive GPU telemetry: evidence does not clearly substantiate an immediate drain or a safe requeue.",
        impacted_gpus=impacted_gpus_list,
        xid_events=all_xids,
        has_uncorrectable_ecc=has_uncorrectable,
        has_correctable_ecc=has_correctable,
        page_retirement_status=page_retire_status,
        reset_status=reset_status,
        diagnostic_status=diag_status,
        evidence_lines=ambiguous_evidence,
        insufficient_reason="; ".join(ambiguous_reasons),
        action_items=[
            "Do not requeue node without running a formal validation diagnostic (e.g., dcgmi diag -r 3).",
            "Collect full dmesg output and nvidia-smi --query-gpu=gpu_name,ecc.errors.uncorrected.aggregate.total,ecc.errors.corrected.aggregate.total --format=csv.",
            "Review host system logs for PCIe AER errors or fabric driver panics.",
        ],
    )


def parse_files(paths: Sequence[str | Path]) -> XidTriageResult:
    """Read and parse one or more log files or directories for Xid/ECC triage."""
    collected_lines: List[str] = []

    for p in paths:
        path_obj = Path(p)
        if not path_obj.exists():
            continue
        if path_obj.is_file():
            try:
                with open(path_obj, "r", encoding="utf-8", errors="replace") as f:
                    collected_lines.extend(f.readlines())
            except Exception:
                pass
        elif path_obj.is_dir():
            for root, _, files in os.walk(path_obj):
                for file_name in sorted(files):
                    fpath = Path(root) / file_name
                    try:
                        with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                            collected_lines.extend(f.readlines())
                    except Exception:
                        pass

    return parse_lines(collected_lines)
