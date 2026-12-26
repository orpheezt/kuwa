# /// script
# requires-python = ">=3.15"
# dependencies = ["typer>=0.30.1","pyyaml>=6.0.5"]
# ///
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_benchmarks as runner


class Resume(unittest.TestCase):
    def test_signature_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "latest/data/benchmark_results.json"
            path.parent.mkdir(parents=True)
            payload = {"metadata": {"signature": "first"}, "results": []}
            runner.checkpoint(path, payload)
            with self.assertRaises(ValueError):
                runner.checkpoint(path, {"bad": float("nan")})
            self.assertEqual(runner.select_run(root, None, False, "first")[1], payload)
            self.assertIsNone(runner.select_run(root, None, False, "second")[1])
            with self.assertRaises(runner.typer.BadParameter):
                runner.select_run(root, "latest", False, "second")


if __name__ == "__main__":
    unittest.main()
