"""Command line interface for gpu-cluster-triage."""

import argparse
import sys
from pathlib import Path
from gpu_cluster_triage.nccl_watchdog import analyze_stalled_ranks, parse_files as parse_nccl_files
from gpu_cluster_triage.xid_classifier import parse_files as parse_xid_files


def cmd_nccl_watchdog(args: argparse.Namespace) -> int:
    """NCCL watchdog-timeout stalled-rank correlation."""
    paths = []
    if args.log_file:
        paths.append(args.log_file)
    if hasattr(args, "files") and args.files:
        paths.extend(args.files)

    if not paths:
        sys.stderr.write("Error: Please provide a log file via --log-file PATH or positional arguments.\n")
        return 1

    rank_records = parse_nccl_files(paths)
    result = analyze_stalled_ranks(rank_records)
    print(result.formatted_report())
    return 0


def cmd_xid_drain_requeue(args: argparse.Namespace) -> int:
    """Xid/ECC drain-requeue triage."""
    paths = []
    if args.log_file:
        paths.append(args.log_file)
    if hasattr(args, "files") and args.files:
        paths.extend(args.files)

    if not paths:
        sys.stderr.write("Error: Please provide a log file via --log-file PATH or positional arguments.\n")
        return 1

    result = parse_xid_files(paths)
    print(result.formatted_report())
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for gpu-cluster-triage."""
    parser = argparse.ArgumentParser(
        prog="gpu-cluster-triage",
        description="GPU cluster triage CLI for NCCL timeout correlation and Xid/ECC drain-requeue analysis.",
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Available subcommands")

    nccl_parser = subparsers.add_parser(
        "nccl-watchdog",
        help="Correlate NCCL watchdog timeouts and identify stalled ranks",
    )
    nccl_parser.add_argument(
        "--log-file",
        help="Path to training or NCCL log file or directory",
        default=None,
    )
    nccl_parser.add_argument(
        "files",
        nargs="*",
        help="Optional additional log file(s) or directory paths",
        default=[],
    )
    nccl_parser.set_defaults(func=cmd_nccl_watchdog)

    xid_parser = subparsers.add_parser(
        "xid-triage",
        help="Triage GPU Xid and uncorrectable ECC errors for node drain/requeue decisions",
    )
    xid_parser.add_argument(
        "--log-file",
        help="Path to dmesg, syslog, or DCGM log file",
        default=None,
    )
    xid_parser.add_argument(
        "files",
        nargs="*",
        help="Optional additional log file(s) or directory paths",
        default=[],
    )
    xid_parser.set_defaults(func=cmd_xid_drain_requeue)

    return parser


def main(argv=None) -> int:
    """Main CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if not hasattr(args, "func"):
        parser.print_help()
        return 0

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
