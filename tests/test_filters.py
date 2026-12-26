import importlib
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from kuwahara import reference_filter

rng = np.random.default_rng(42)
rgb = rng.random((9, 11, 3), dtype=np.float32)


class Filters(unittest.TestCase):
    backend: str
    variants: dict

    @classmethod
    def setUpClass(cls) -> None:
        backend = os.environ.get("BACKEND")
        if not backend:
            raise unittest.SkipTest("Set BACKEND env var to run backend filter tests")
        cls.backend = backend
        cls.variants = importlib.import_module(f"kuwahara_{backend}._cli").variants

    def test_variants(self):
        ramp = np.broadcast_to(np.arange(8, dtype=np.float32) / 8, (8, 8)).copy()
        for name, fn in self.variants.items():
            for k in [1, 2, 4, 19]:
                with self.assertRaises(ValueError):
                    fn(rgb, k)
            for image, k in [
                (rgb, 5),
                (rng.random((7, 9), dtype=np.float32), 3),
                (np.full_like(rgb, 0.5), 3),
                (ramp, 3),
                ((ramp > 0.5).astype(np.float32), 3),
            ]:
                with self.subTest(name=name, k=k, shape=image.shape):
                    np.testing.assert_allclose(
                        fn(image, k), reference_filter(image, k), atol=2e-6
                    )

    def test_invalid_method(self):
        kernel_mod = importlib.import_module(f"kuwahara_{self.backend}._kernel")
        if self.backend == "torch":
            import torch

            x = torch.from_numpy(rgb.transpose(2, 0, 1)[None])
            with self.assertRaises(ValueError):
                kernel_mod._filter_torch(x, 5, method="bogus")
        else:
            fn = getattr(kernel_mod, f"kuwahara_filter_{self.backend}")
            with self.assertRaises(ValueError):
                fn(rgb, 5, method="bogus")

    def test_export(self):
        if self.backend == "numba":
            self.skipTest("No export")
        export = importlib.import_module(f"kuwahara_{self.backend}._export")
        with TemporaryDirectory() as temp:
            export.export_model(9, 11, 3, 5, temp)
            x = rgb.transpose(2, 0, 1)[None]
            if self.backend == "torch":
                import torch

                model = torch.export.load(Path(temp) / "kuwahara.pt2").module()
                out = model(torch.from_numpy(x)).detach().numpy()
            else:
                import jax

                model = jax.export.deserialize(
                    bytearray((Path(temp) / "kuwahara.jax_export").read_bytes())
                )
                out = np.asarray(model.call(jax.numpy.asarray(x)))
            np.testing.assert_allclose(
                out[0].transpose(1, 2, 0), reference_filter(rgb, 5), atol=2e-6
            )


if __name__ == "__main__":
    unittest.main()
