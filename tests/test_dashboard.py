from unittest.mock import patch
import subprocess
import unittest

from scripts import dashboard as lab


class DashboardTests(unittest.TestCase):
    def test_presets_are_isolated(self):
        for kind in lab.PRESETS:
            args = lab.command(kind, "example")
            self.assertEqual(args[args.index("--network") + 1], "none")
            self.assertTrue(args[args.index("--mount") + 1].endswith(",readonly"))
            self.assertIn("/workspace/experiments/raw", args)
        with self.assertRaises(KeyError):
            lab.command("unknown", "example")

    def test_busy_worker_rejects_second_run(self):
        with patch.object(lab, "active", {"id": "running"}):
            self.assertIsNone(lab.launch("demo"))

    def test_run_history(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as folder, patch.object(lab, "STORE", Path(folder)):
            with patch.object(lab.subprocess, "run") as run:
                for i, code in enumerate([0, 1]):
                    run.side_effect = [
                        subprocess.CompletedProcess([], 0, "commit"),
                        subprocess.CompletedProcess([], code, '[{"round":1}]', "error"),
                    ]
                    lab.execute(dict(id=str(i), started=str(i), kind="demo", samples=128))
            failed, success = lab.history()
            self.assertEqual(failed["status"], "Failed")
            self.assertEqual(success["metrics"], [{"round": 1}])
            self.assertIsNone(lab.active)
