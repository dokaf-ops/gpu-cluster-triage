"""Unit and integration tests for GPU Xid/ECC failure classifier."""

from pathlib import Path
import pytest

from gpu_cluster_triage.xid_classifier import (
    TriageRecommendation,
    XidTriageResult,
    parse_lines,
    parse_files,
)

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_clear_drain_fatal_xid_48_double_bit():
    lines = [
        "[1000.12] NVRM: Xid (PCI:0000:07:00.0): 48, pid=1234, Double Bit ECC Error",
        "[1000.13] Volatile Uncorrectable Errors: 1",
    ]
    result = parse_lines(lines)
    assert result.recommendation == TriageRecommendation.DRAIN_IMMEDIATELY
    assert result.has_uncorrectable_ecc is True
    assert 48 in result.xid_events
    assert any("PCI:0000:07:00.0" in gpu for gpu in result.impacted_gpus)
    assert len(result.evidence_lines) >= 1
    assert "drain" in result.action_items[0].lower()


def test_clear_drain_gpu_fallen_off_bus_xid_79():
    lines = [
        "[2041.55] NVRM: Xid (PCI:0000:0f:00.0): 79, pid=4321, GPU has fallen off the bus.",
    ]
    result = parse_lines(lines)
    assert result.recommendation == TriageRecommendation.DRAIN_IMMEDIATELY
    assert 79 in result.xid_events
    assert len(result.evidence_lines) == 1
    assert "79" in result.summary


def test_clear_drain_failed_page_retirement_xid_64():
    lines = [
        "[3010.01] NVRM: Xid (PCI:0000:01:00.0): 64, pid=9988, Page Retirement failed",
        "[3010.02] Dynamic page retirement failed: retirement table full",
    ]
    result = parse_lines(lines)
    assert result.recommendation == TriageRecommendation.DRAIN_IMMEDIATELY
    assert result.page_retirement_status == "FAILED"
    assert len(result.evidence_lines) >= 1


def test_clear_drain_failed_row_remap_xid_63():
    lines = [
        "[4010.01] NVRM: Xid (PCI:0000:02:00.0): 63, pid=7711, Row Remapping failed",
    ]
    result = parse_lines(lines)
    assert result.recommendation == TriageRecommendation.DRAIN_IMMEDIATELY
    assert 63 in result.xid_events


def test_clear_drain_uncontained_ecc_xid_95():
    lines = [
        "[5010.01] NVRM: Xid (PCI:0000:03:00.0): 95, pid=5544, Uncontained ECC error",
    ]
    result = parse_lines(lines)
    assert result.recommendation == TriageRecommendation.DRAIN_IMMEDIATELY
    assert result.has_uncorrectable_ecc is True


def test_monitor_single_bit_ecc_with_page_retirement():
    lines = [
        "[6010.10] NVRM: Xid (PCI:0000:0f:00.0): 92, pid=1122, High single-bit ECC error rate",
        "[6010.11] Single Bit ECC error detected at address 0x00000005a0340000",
        "[6010.12] page 0x00000005a0340000 successfully retired",
        "[6010.13] NVRM: Xid (PCI:0000:0f:00.0): 94, pid=1122, Contained ECC error",
        "[6010.14] Aggregate Correctable Errors: 2",
    ]
    result = parse_lines(lines)
    assert result.recommendation == TriageRecommendation.MONITOR
    assert result.has_correctable_ecc is True
    assert result.has_uncorrectable_ecc is False
    assert result.page_retirement_status == "SUCCESS"
    assert len(result.evidence_lines) >= 2


def test_validate_then_requeue_clean_reset_and_diag_pass():
    lines = [
        "[7010.00] nvidia-smi --gpu-reset: GPU reset successful on all 8 devices",
        "[7010.01] dmesg: GPU 0000:41:00.0 reset completed successfully",
        "[7015.00] DCGM diagnostic: Passed (level 3 comprehensive burn-in and memory test)",
        "[7015.01] All diagnostic tests passed. No errors found.",
    ]
    result = parse_lines(lines)
    assert result.recommendation == TriageRecommendation.VALIDATE_THEN_REQUEUE
    assert result.reset_status == "SUCCESS"
    assert result.diagnostic_status == "PASSED"
    assert len(result.evidence_lines) >= 2


def test_insufficient_evidence_empty():
    result = parse_lines([])
    assert result.recommendation == TriageRecommendation.INSUFFICIENT_EVIDENCE
    assert result.insufficient_reason is not None


def test_insufficient_evidence_garbage():
    lines = [
        "systemd[1]: Started User Manager for UID 1000.",
        "sshd[5432]: Accepted publickey for ubuntu from 10.0.0.1 port 50220",
        "kernel: Linux version 5.15.0-1034-nvidia (buildd@lcy02-amd64-077)",
    ]
    result = parse_lines(lines)
    assert result.recommendation == TriageRecommendation.INSUFFICIENT_EVIDENCE
    assert "no recognized" in result.insufficient_reason.lower()


def test_insufficient_evidence_reset_without_diagnostic_pass():
    lines = [
        "[8000.10] nvidia-smi --gpu-reset: GPU reset successful on all 8 devices",
    ]
    result = parse_lines(lines)
    assert result.recommendation == TriageRecommendation.INSUFFICIENT_EVIDENCE
    assert "diagnostic" in result.insufficient_reason.lower()


def test_insufficient_evidence_unknown_xid_without_context():
    lines = [
        "[9000.10] NVRM: Xid (PCI:0000:08:00.0): 13, pid=2233, Unknown non-fatal event",
    ]
    result = parse_lines(lines)
    assert result.recommendation == TriageRecommendation.INSUFFICIENT_EVIDENCE
    assert "non-standard" in result.insufficient_reason.lower() or "context" in result.insufficient_reason.lower()


def test_synthetic_example_bundle_drain():
    drain_file = EXAMPLES_DIR / "synthetic_xid_drain.log"
    assert drain_file.exists()
    result = parse_files([drain_file])
    assert result.recommendation == TriageRecommendation.DRAIN_IMMEDIATELY
    assert result.has_uncorrectable_ecc is True
    assert 48 in result.xid_events
    report = result.formatted_report()
    assert "Recommendation: DRAIN_IMMEDIATELY" in report
    assert "Cited Evidence Lines:" in report


def test_synthetic_example_bundle_monitor():
    monitor_file = EXAMPLES_DIR / "synthetic_xid_monitor.log"
    assert monitor_file.exists()
    result = parse_files([monitor_file])
    assert result.recommendation == TriageRecommendation.MONITOR
    assert result.has_correctable_ecc is True
    assert result.has_uncorrectable_ecc is False
    report = result.formatted_report()
    assert "Recommendation: MONITOR" in report


def test_synthetic_example_bundle_requeue():
    requeue_file = EXAMPLES_DIR / "synthetic_xid_requeue.log"
    assert requeue_file.exists()
    result = parse_files([requeue_file])
    assert result.recommendation == TriageRecommendation.VALIDATE_THEN_REQUEUE
    assert result.reset_status == "SUCCESS"
    assert result.diagnostic_status == "PASSED"
    report = result.formatted_report()
    assert "Recommendation: VALIDATE_THEN_REQUEUE" in report


def test_parse_files_nonexistent_and_empty():
    result = parse_files(["/nonexistent/path/to/log.txt"])
    assert result.recommendation == TriageRecommendation.INSUFFICIENT_EVIDENCE
