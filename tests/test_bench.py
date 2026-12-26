import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from typer.testing import CliRunner

from kuwahara import make_bench_app, reference_filter


class Benchmark(unittest.TestCase):
    def test_single_sample(self):
        with TemporaryDirectory() as tmp:
            files = set()
            for backend in ("a", "b"):
                app = make_bench_app({"default": reference_filter}, backend)
                for name in ("first", "second"):
                    image = Path(tmp) / f"{name}.png"
                    Image.new("RGB", (8, 8)).save(image)
                    result = CliRunner().invoke(
                        app,
                        [str(image), "--save-output-dir", tmp, "--runs", "1", "--json"],
                    )
                    self.assertEqual(result.exit_code, 0, result.output)
                    row = json.loads(result.stdout)
                    self.assertIsNone(row["ci_95"])
                    self.assertEqual(len(row["timing_ms"]["samples"]), 1)
                    files.add(row["files"]["output"])
                self.assertNotEqual(
                    CliRunner().invoke(app, [str(image), "--runs", "0"]).exit_code, 0
                )
            self.assertEqual(len(files), 4)


if __name__ == "__main__":
    unittest.main()
