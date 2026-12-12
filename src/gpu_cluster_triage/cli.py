"""Command line interface for gpu-cluster-triage."""

import argparse
import sys


def cmd_nccl_watchdog(args: argparse.Namespace) -> int:
    """NCCL watchdog-timeout stalled-rank correlation."""
    sys.stderr.write("Error: 'nccl-watchdog' subcommand is not yet implemented.
")
    return 1


def cmd_xid_drain_requeue(args: argparse.Namespace) -> int:
    """Xid/ECC drain-requeue triage."""
    sys.stderr.write("Error: 'xid-triage' subcommand is not yet implemented.
")
    return 1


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
        help="Path to training or NCCL log file",
        default=None,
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
