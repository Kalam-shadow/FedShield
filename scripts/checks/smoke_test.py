"""Check core package imports and a small CKKS arithmetic round trip."""

from __future__ import annotations

import importlib
import importlib.metadata
import math

import tenseal as ts
import torch

from fedshield.config import seed_everything


def main() -> None:
    packages = (
        "torch",
        "flwr",
        "opacus",
        "tenseal",
        "fastapi",
        "uvicorn",
        "numpy",
        "PyYAML",
        "torchvision",
    )
    module_names = {"PyYAML": "yaml"}
    for package in packages:
        importlib.import_module(module_names.get(package, package))
        print(f"{package}=={importlib.metadata.version(package)}")

    seed_everything(42)
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 40, 60],
    )
    context.global_scale = 2**40
    vector = ts.ckks_vector(context, [1.25, -2.5])
    actual = (vector + vector).decrypt()
    expected = [2.5, -5.0]
    if len(actual) != len(expected) or not all(
        math.isclose(value, target, rel_tol=1e-4, abs_tol=1e-4)
        for value, target in zip(actual, expected, strict=True)
    ):
        raise RuntimeError(f"CKKS smoke test mismatch: expected {expected}, got {actual}")

    print(
        "CKKS context and encrypted addition passed; "
        f"CUDA available: {torch.cuda.is_available()}"
    )


if __name__ == "__main__":
    main()
