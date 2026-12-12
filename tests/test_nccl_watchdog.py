"""Tests for nccl_watchdog module."""

import tempfile
from pathlib import Path
import pytest

from gpu_cluster_triage.nccl_watchdog import (
    RankRecord,
    TriageResult,
    analyze_stalled_ranks,
    extract_op,
    extract_rank,
    extract_rank_from_filename,
    extract_sequence,
    parse_files,
    parse_log_lines,
)


def test_extract_rank():
    assert extract_rank("[Rank 0] Timeout") == 0
    assert extract_rank("[rank 3] SeqNum=10") == 3
    assert extract_rank("Rank 2: hello") == 2
    assert extract_rank("node1:1234:1234 [1] NCCL INFO") == 1
    assert extract_rank("arbitrary text", default_rank=7) == 7


def test_extract_rank_from_filename():
    assert extract_rank_from_filename("rank_0.log") == 0
    assert extract_rank_from_filename("rank3.log") == 3
    assert extract_rank_from_filename("node0_rank_2.txt") == 2
    assert extract_rank_from_filename("unknown.log") is None


def test_extract_sequence_and_op():
    line = "[Rank 0] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=125, OpType=ALLREDUCE)"
    assert extract_sequence(line) == 125
    assert extract_op(line) == "ALLREDUCE"

    hex_line = "node0:1234:1234 [0] NCCL INFO AllReduce: opCount 0x7c"
    assert extract_sequence(hex_line) == 124
    assert extract_op(hex_line) == "ALLREDUCE"


def test_conviction_case_single_stalled_rank():
    """Test conviction when rank 3 stalls on seq 124 while ranks 0, 1, 2 reach seq 125."""
    log_content = [
        "[Rank 0] Collective sequence: 124 Op: ALLREDUCE status: completed",
        "[Rank 1] Collective sequence: 124 Op: ALLREDUCE status: completed",
        "[Rank 2] Collective sequence: 124 Op: ALLREDUCE status: completed",
        "[Rank 3] Collective sequence: 124 Op: ALLREDUCE status: started",
        "[Rank 0] Collective sequence: 125 Op: ALLREDUCE status: started",
        "[Rank 1] Collective sequence: 125 Op: ALLREDUCE status: started",
        "[Rank 2] Collective sequence: 125 Op: ALLREDUCE status: started",
        "[Rank 0] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=125, OpType=ALLREDUCE)",
        "[Rank 1] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=125, OpType=ALLREDUCE)",
        "[Rank 2] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=125, OpType=ALLREDUCE)",
    ]
    records = parse_log_lines(log_content)
    result = analyze_stalled_ranks(records)

    assert result.is_conclusive is True
    assert result.stalled_ranks == [3]
    assert result.target_sequence == 125
    assert result.stalled_sequence == 124
    assert set(result.advanced_ranks) == {0, 1, 2}
    assert len(result.conviction_evidence) > 0
    assert any("[Stalled Rank 3]" in ev for ev in result.conviction_evidence)
    assert any("[Advanced Rank 0]" in ev for ev in result.conviction_evidence)
    report = result.formatted_report()
    assert "CONVICTED" in report
    assert "Stalled Rank(s): [3]" in report


def test_conviction_case_multiple_stalled_ranks():
    """Test conviction when both rank 2 and rank 3 stall on seq 124."""
    log_content = [
        "[Rank 0] Collective sequence 125 (ALLREDUCE) started",
        "[Rank 1] Collective sequence 125 (ALLREDUCE) started",
        "[Rank 2] Collective sequence 124 (ALLREDUCE) in progress",
        "[Rank 3] Collective sequence 124 (ALLREDUCE) in progress",
        "[Rank 0] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=125)",
        "[Rank 1] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=125)",
    ]
    records = parse_log_lines(log_content)
    result = analyze_stalled_ranks(records)

    assert result.is_conclusive is True
    assert set(result.stalled_ranks) == {2, 3}
    assert result.target_sequence == 125
    assert result.stalled_sequence == 124


def test_conviction_case_per_rank_files(tmp_path: Path):
    """Test parsing a directory of per-rank log files."""
    r0 = tmp_path / "rank_0.log"
    r0.write_text("SeqNum=50 OpType=ALLGATHER\nWatchdog timeout WorkNCCL(SeqNum=51)\n")
    r1 = tmp_path / "rank_1.log"
    r1.write_text("SeqNum=50 OpType=ALLGATHER\nWatchdog timeout WorkNCCL(SeqNum=51)\n")
    r2 = tmp_path / "rank_2.log"
    r2.write_text("SeqNum=50 OpType=ALLGATHER\nLast progress seq 50\n")

    records = parse_files([tmp_path])
    result = analyze_stalled_ranks(records)

    assert result.is_conclusive is True
    assert result.stalled_ranks == [2]
    assert result.target_sequence == 51
    assert result.stalled_sequence == 50


def test_insufficient_evidence_single_rank():
    """Test insufficient evidence when logs only contain a single rank."""
    log_content = [
        "[Rank 0] Collective sequence: 125 Op: ALLREDUCE status: started",
        "[Rank 0] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=125, OpType=ALLREDUCE)",
    ]
    records = parse_log_lines(log_content)
    result = analyze_stalled_ranks(records)

    assert result.is_conclusive is False
    assert "only 1 rank" in result.insufficient_reason
    assert "INSUFFICIENT_EVIDENCE" in result.formatted_report()


def test_insufficient_evidence_all_ranks_at_same_sequence():
    """Test inconclusive when all ranks reached the exact same sequence."""
    log_content = [
        "[Rank 0] Collective sequence: 125 Op: ALLREDUCE status: started",
        "[Rank 1] Collective sequence: 125 Op: ALLREDUCE status: started",
        "[Rank 0] Watchdog timeout seq 125",
        "[Rank 1] Watchdog timeout seq 125",
    ]
    records = parse_log_lines(log_content)
    result = analyze_stalled_ranks(records)

    assert result.is_conclusive is False
    assert "same collective sequence" in result.insufficient_reason


def test_insufficient_evidence_no_sequence_numbers():
    """Test logs that mention ranks but no collective sequence numbers."""
    log_content = [
        "[Rank 0] NCCL INFO Initialized communicator",
        "[Rank 1] NCCL INFO Initialized communicator",
        "[Rank 0] NCCL WARN generic watchdog timeout",
    ]
    records = parse_log_lines(log_content)
    result = analyze_stalled_ranks(records)

    assert result.is_conclusive is False
    assert "No collective sequence numbers found" in result.insufficient_reason


def test_malformed_input_empty():
    """Test handling of empty log files."""
    records = parse_log_lines([])
    result = analyze_stalled_ranks(records)

    assert result.is_conclusive is False
    assert "No rank identifiers" in result.insufficient_reason


def test_malformed_input_garbage_lines():
    """Test handling of corrupted/random string content."""
    garbage = [
        "@@@$$$%^&*()_+!!\x00\x01\x02\xff",
        "random non-log text line 12345",
        "=== ERROR: segmentation fault ===",
    ]
    records = parse_log_lines(garbage)
    result = analyze_stalled_ranks(records)

    assert result.is_conclusive is False


def test_malformed_input_nonexistent_path():
    """Test parsing non-existent paths does not raise exceptions."""
    records = parse_files([Path("/nonexistent/path/to/log.txt")])
    result = analyze_stalled_ranks(records)

    assert result.is_conclusive is False
