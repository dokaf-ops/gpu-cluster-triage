"""NCCL collective timeout watchdog triage and stalled-rank locator.

Extracts rank progress and collective sequence progression from multi-rank
distributed training logs or watchdog traces. Identifies stalled ranks that
failed to advance to the collective sequence reached by peers.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


_RANK_RE = [
    re.compile(r"\[(?:Rank|rank|RANK)\s*[:=]?\s*(\d+)\]"),
    re.compile(r"\b(?:Rank|rank|RANK)\s*[:=]?\s*(\d+)\b"),
    re.compile(r"\[(\d+)\]\s+NCCL", re.IGNORECASE),
    re.compile(r":\d+:\d+\s+\[(\d+)\]"),
    re.compile(r"\brank_(\d+)\b", re.IGNORECASE),
]

_FILENAME_RANK_RE = re.compile(r"(?:^|[\W_])rank[\W_]?(\d+)(?:[\W_]|$)", re.IGNORECASE)

_SEQ_RE = [
    re.compile(r"\bSeqNum\s*=\s*(\d+)\b", re.IGNORECASE),
    re.compile(r"\b(?:seq|seq_num|sequence|seqnum)\s*[:= ]\s*(\d+)\b", re.IGNORECASE),
    re.compile(r"\bcollective\s+(?:operation\s+)?sequence\s*[:= ]?\s*(\d+)\b", re.IGNORECASE),
    re.compile(r"\bopCount\s+(?:0x([0-9a-fA-F]+)|(\d+))\b", re.IGNORECASE),
]

_OP_RE = [
    re.compile(r"\bOpType\s*=\s*([A-Za-z0-9_]+)\b", re.IGNORECASE),
    re.compile(r"\b(?:Op|operation)\s*[:=]\s*([A-Za-z0-9_]+)\b", re.IGNORECASE),
    re.compile(r"\bNCCL\s+INFO\s+([A-Za-z0-9_]+):", re.IGNORECASE),
    re.compile(
        r"\b(ALLREDUCE|ALLGATHER|REDUCESCATTER|BROADCAST|ALLTOALL|BARRIER|REDUCE)\b",
        re.IGNORECASE,
    ),
]

_TIMEOUT_RE = re.compile(
    r"timeout|timed out|watchdog caught collective operation timeout|Timeout waiting for",
    re.IGNORECASE,
)

_COMPLETED_RE = re.compile(r"completed|finished|succeeded", re.IGNORECASE)


@dataclass
class RankRecord:
    rank: int
    max_sequence: Optional[int] = None
    last_op: Optional[str] = None
    completed_sequences: Set[int] = field(default_factory=set)
    started_sequences: Set[int] = field(default_factory=set)
    timed_out_sequences: Set[int] = field(default_factory=set)
    evidence_lines: List[str] = field(default_factory=list)
    timeout_lines: List[str] = field(default_factory=list)
    last_progress_line: Optional[str] = None


@dataclass
class TriageResult:
    is_conclusive: bool
    stalled_ranks: List[int] = field(default_factory=list)
    target_sequence: Optional[int] = None
    stalled_sequence: Optional[int] = None
    advanced_ranks: List[int] = field(default_factory=list)
    conviction_evidence: List[str] = field(default_factory=list)
    rank_records: Dict[int, RankRecord] = field(default_factory=dict)
    insufficient_reason: Optional[str] = None
    summary: str = ""

    def formatted_report(self) -> str:
        lines = [
            "NCCL Watchdog Triage Report",
            "===========================",
        ]
        if self.is_conclusive:
            lines.append("Status: CONVICTED")
            lines.append(f"Stalled Rank(s): {self.stalled_ranks}")
            if self.target_sequence is not None:
                lines.append(f"Target Collective Sequence: {self.target_sequence}")
            if self.stalled_sequence is not None:
                lines.append(f"Stalled Sequence: {self.stalled_sequence}")
            lines.append("")
            lines.append("Rank Progress Summary:")
            for rank in sorted(self.rank_records.keys()):
                rec = self.rank_records[rank]
                status = "STALLED" if rank in self.stalled_ranks else "advanced"
                lines.append(
                    f"  - Rank {rank}: max_sequence={rec.max_sequence} ({status})"
                )
            lines.append("")
            lines.append("Conviction Evidence:")
            for ev in self.conviction_evidence:
                lines.append(f"  {ev}")
            lines.append("")
            lines.append(f"Summary: {self.summary}")
        else:
            lines.append("Status: INSUFFICIENT_EVIDENCE")
            lines.append(f"Reason: {self.insufficient_reason}")
            if self.rank_records:
                lines.append("")
                lines.append("Observed Ranks:")
                for rank in sorted(self.rank_records.keys()):
                    rec = self.rank_records[rank]
                    lines.append(f"  - Rank {rank}: max_sequence={rec.max_sequence}")
            lines.append("")
            lines.append(f"Summary: {self.summary}")
        return "\n".join(lines)


def extract_rank_from_filename(filename: str) -> Optional[int]:
    """Infer rank number from filename like rank_0.log, rank3.txt, node1_rank2.log."""
    m = _FILENAME_RANK_RE.search(filename)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            pass
    return None


def extract_rank(line: str, default_rank: Optional[int] = None) -> Optional[int]:
    """Extract rank integer from log line, falling back to default_rank."""
    for pat in _RANK_RE:
        m = pat.search(line)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                continue
    return default_rank


def extract_sequence(line: str) -> Optional[int]:
    """Extract collective sequence number from line."""
    for pat in _SEQ_RE:
        m = pat.search(line)
        if m:
            groups = m.groups()
            if groups[0]:
                val = groups[0]
                try:
                    if "opCount" in pat.pattern:
                        return int(val, 16)
                    return int(val, 10)
                except ValueError:
                    continue
            elif len(groups) > 1 and groups[1]:
                try:
                    return int(groups[1], 10)
                except ValueError:
                    continue
    return None


def extract_op(line: str) -> Optional[str]:
    """Extract collective operation name (ALLREDUCE, ALLGATHER, etc.)."""
    for pat in _OP_RE:
        m = pat.search(line)
        if m:
            return m.group(1).upper()
    return None


def parse_log_lines(
    lines: Iterable[str], default_rank: Optional[int] = None
) -> Dict[int, RankRecord]:
    """Parse iterable of log lines into per-rank records."""
    ranks: Dict[int, RankRecord] = {}

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        rank = extract_rank(line, default_rank=default_rank)
        if rank is None:
            continue

        if rank not in ranks:
            ranks[rank] = RankRecord(rank=rank)
        rec = ranks[rank]

        seq = extract_sequence(line)
        op = extract_op(line)
        if op and not rec.last_op:
            rec.last_op = op

        is_timeout = bool(_TIMEOUT_RE.search(line))
        is_completed = bool(_COMPLETED_RE.search(line))

        if seq is not None:
            if rec.max_sequence is None or seq > rec.max_sequence:
                rec.max_sequence = seq
                rec.last_progress_line = line
            if is_completed:
                rec.completed_sequences.add(seq)
            else:
                rec.started_sequences.add(seq)

            if is_timeout:
                rec.timed_out_sequences.add(seq)
                rec.timeout_lines.append(line)
        elif is_timeout:
            rec.timeout_lines.append(line)

        rec.evidence_lines.append(line)

    return ranks


def parse_files(paths: Sequence[str | Path]) -> Dict[int, RankRecord]:
    """Parse one or more files or directories into aggregated RankRecords."""
    aggregated: Dict[int, RankRecord] = {}

    def merge_records(incoming: Dict[int, RankRecord]) -> None:
        for r, rec in incoming.items():
            if r not in aggregated:
                aggregated[r] = rec
            else:
                target = aggregated[r]
                if rec.max_sequence is not None:
                    if target.max_sequence is None or rec.max_sequence > target.max_sequence:
                        target.max_sequence = rec.max_sequence
                        target.last_progress_line = rec.last_progress_line
                target.completed_sequences.update(rec.completed_sequences)
                target.started_sequences.update(rec.started_sequences)
                target.timed_out_sequences.update(rec.timed_out_sequences)
                target.evidence_lines.extend(rec.evidence_lines)
                target.timeout_lines.extend(rec.timeout_lines)
                if rec.last_op:
                    target.last_op = rec.last_op

    for p in paths:
        path = Path(p)
        if not path.exists():
            continue
        if path.is_dir():
            for child in sorted(path.iterdir()):
                if child.is_file():
                    def_rank = extract_rank_from_filename(child.name)
                    try:
                        text = child.read_text(encoding="utf-8", errors="replace")
                        merge_records(parse_log_lines(text.splitlines(), default_rank=def_rank))
                    except Exception:
                        pass
        elif path.is_file():
            def_rank = extract_rank_from_filename(path.name)
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                merge_records(parse_log_lines(text.splitlines(), default_rank=def_rank))
            except Exception:
                pass

    return aggregated


def analyze_stalled_ranks(rank_records: Dict[int, RankRecord]) -> TriageResult:
    """Analyze rank records to pinpoint stalled ranks with conviction evidence."""
    if not rank_records:
        return TriageResult(
            is_conclusive=False,
            insufficient_reason="No rank identifiers or NCCL collective logs found.",
            summary="Insufficient logs: no ranks or collective sequences detected.",
        )

    ranks_with_seq = {r: rec for r, rec in rank_records.items() if rec.max_sequence is not None}
    if not ranks_with_seq:
        return TriageResult(
            is_conclusive=False,
            rank_records=rank_records,
            insufficient_reason="No collective sequence numbers found in logs across any rank.",
            summary="Insufficient logs: sequence progression missing.",
        )

    if len(ranks_with_seq) < 2:
        single_rank = next(iter(ranks_with_seq.keys()))
        return TriageResult(
            is_conclusive=False,
            rank_records=rank_records,
            insufficient_reason=(
                f"Logs contain sequence data for only 1 rank (Rank {single_rank}). "
                "Correlating collective watchdog stalls requires logs from at least 2 ranks."
            ),
            summary=f"Insufficient ranks: only Rank {single_rank} observed.",
        )

    max_seq_overall = max(rec.max_sequence for rec in ranks_with_seq.values())
    min_seq_overall = min(rec.max_sequence for rec in ranks_with_seq.values())

    if max_seq_overall == min_seq_overall:
        return TriageResult(
            is_conclusive=False,
            rank_records=rank_records,
            target_sequence=max_seq_overall,
            insufficient_reason=(
                f"All {len(ranks_with_seq)} ranks reached the same collective sequence ({max_seq_overall}). "
                "No single rank lagged on a preceding sequence. The timeout may be caused by an external "
                "network partition or an unmonitored rank."
            ),
            summary=f"Inconclusive: all observed ranks reached sequence {max_seq_overall}.",
        )

    advanced_ranks = [r for r, rec in ranks_with_seq.items() if rec.max_sequence == max_seq_overall]
    stalled_ranks = [r for r, rec in ranks_with_seq.items() if rec.max_sequence < max_seq_overall]

    stalled_sequence = max(ranks_with_seq[r].max_sequence for r in stalled_ranks)

    conviction_evidence: List[str] = []

    for r in stalled_ranks:
        rec = ranks_with_seq[r]
        if rec.last_progress_line:
            conviction_evidence.append(
                f"[Stalled Rank {r}] stuck at seq {rec.max_sequence}: {rec.last_progress_line}"
            )
        else:
            conviction_evidence.append(
                f"[Stalled Rank {r}] stalled at sequence {rec.max_sequence} while peers advanced to {max_seq_overall}"
            )

    for r in advanced_ranks:
        rec = ranks_with_seq[r]
        if rec.timeout_lines:
            conviction_evidence.append(
                f"[Advanced Rank {r}] timeout at seq {max_seq_overall}: {rec.timeout_lines[-1]}"
            )
        elif rec.last_progress_line:
            conviction_evidence.append(
                f"[Advanced Rank {r}] advanced to seq {max_seq_overall}: {rec.last_progress_line}"
            )

    stalled_str = ", ".join(f"Rank {r}" for r in stalled_ranks)
    advanced_str = ", ".join(f"Rank {r}" for r in advanced_ranks)
    summary = (
        f"{stalled_str} failed to arrive at collective sequence {max_seq_overall}; "
        f"remained stalled on preceding sequence {stalled_sequence} while peers ({advanced_str}) "
        f"advanced and timed out."
    )

    return TriageResult(
        is_conclusive=True,
        stalled_ranks=stalled_ranks,
        target_sequence=max_seq_overall,
        stalled_sequence=stalled_sequence,
        advanced_ranks=advanced_ranks,
        conviction_evidence=conviction_evidence,
        rank_records=rank_records,
        summary=summary,
    )
