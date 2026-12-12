"""Smoke tests for gpu_cluster_triage CLI."""

import unittest
from gpu_cluster_triage.cli import build_parser


class TestCLISmoke(unittest.TestCase):
    """Basic smoke tests for CLI argument parsing."""

    def test_build_parser(self):
        """Test that the parser builds without errors and has expected subcommands."""
        parser = build_parser()
        self.assertIsNotNone(parser)
        self.assertEqual(parser.prog, "gpu-cluster-triage")

    def test_help_output(self):
        """Test that help output contains the expected subcommands."""
        parser = build_parser()
        help_text = parser.format_help()
        self.assertIn("nccl-watchdog", help_text)
        self.assertIn("xid-triage", help_text)


if __name__ == "__main__":
    unittest.main()
