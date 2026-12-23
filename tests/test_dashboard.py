from unittest.mock import patch
import subprocess
import unittest

from scripts import dashboard as lab


class DashboardTests(unittest.TestCase):
    def test_loopback_origins_and_private_forwards(self):
        origins = lab.dashboard_origins(8765, "http://localhost:9000")
        self.assertEqual(origins, {
            "localhost:8765": "http://localhost:8765",
            "127.0.0.1:8765": "http://127.0.0.1:8765",
            "[::1]:8765": "http://[::1]:8765",
            "localhost:9000": "http://localhost:9000",
        })
        tunnel = "https://lab.example.org:8443"
        origins = lab.dashboard_origins(80, tunnel)
        self.assertEqual(origins["localhost"], "http://localhost")
        self.assertEqual(origins["lab.example.org:8443"], tunnel)
        self.assertNotIn("lab.example.org", origins)

    def test_invalid_forward_origin(self):
        for origin in (
            "http://lab.example.org", "http://localhost.example.org", "https://",
            "https://lab.example.org/path", "https://user@lab.example.org",
            "https://lab.example.org:65536", "https://lab.example.org:0",
            "https://lab.example.org:１２３", "https://lab.example.org?key=value",
        ):
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                lab.dashboard_origins(8765, origin)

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
