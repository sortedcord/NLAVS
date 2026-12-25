#!/usr/bin/env python3
"""Inspect the geometry (norms + cosine similarity matrix) of the 11 extracted NLAVS basis vectors."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import gguf  # type: ignore

ROOT = Path(__file__).resolve().parent
AXES = json.loads((ROOT / "axes.json").read_text(encoding="utf-8"))["axes"]
VEC_DIR = ROOT / "vectors"


def load_mid_layer_vec(path: Path, layers: range = range(10, 23)) -> tuple[np.ndarray, float]:
    reader = gguf.GGUFReader(str(path))
    parts = []
    norms = []
    for t in reader.tensors:
        try:
            idx = int(t.name.split(".")[-1])
        except ValueError:
            continue
        arr = np.array(t.data, dtype=np.float32).ravel()
        norms.append(float(np.linalg.norm(arr)))
        if idx in layers:
            parts.append(arr)
    return np.concatenate(parts), float(np.mean(norms))


def main() -> None:
    vecs = {}
    print("=== Axis Vector Norms (mean across layers) ===")
    for a in AXES:
        v, n = load_mid_layer_vec(VEC_DIR / f"{a}.gguf")
        vecs[a] = v
        print(f"  {a:14s}: mean_layer_norm = {n:.4f}")

    print("\n=== Cosine Similarity Matrix (layers 10-22) ===")
    header = " " * 13 + "".join(f"{a[:5]:>7s}" for a in AXES)
    print(header)
    for a1 in AXES:
        row = f"{a1[:12]:12s} "
        for a2 in AXES:
            v1, v2 = vecs[a1], vecs[a2]
            cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12))
            row += f"{cos:+7.2f}"
        print(row)


if __name__ == "__main__":
    main()
