"""Tests for CLI entry point."""

import unittest
from gpu_cluster_triage.cli import build_parser, main


class TestCLI(unittest.TestCase):
    """Tests for CLI argument parsing and execution."""

    def test_build_parser(self):
        parser = build_parser()
        self.assertIsNotNone(parser)
        self.assertEqual(parser.prog, "gpu-cluster-triage")

    def test_help_output(self):
        parser = build_parser()
        help_text = parser.format_help()
        self.assertIn("nccl-watchdog", help_text)
        self.assertIn("xid-triage", help_text)

    def test_nccl_watchdog_missing_args(self):
        ret = main(["nccl-watchdog"])
        self.assertEqual(ret, 1)

    def test_nccl_watchdog_with_example_bundle(self):
        example_path = "examples/synthetic_nccl_timeout.log"
        ret = main(["nccl-watchdog", "--log-file", example_path])
        self.assertEqual(ret, 0)


if __name__ == "__main__":
    unittest.main()
