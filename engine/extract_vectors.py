#!/usr/bin/env python3
"""Extract all 11 NLAVS OCC+PAD basis steering vectors from a GGUF model
using llama.cpp's llama-cvector-generator (--method mean so +axis always points positive).

Environment variables (or CLI flags):
  NLAVS_MODEL_PATH   Path to the GGUF model (required if --model is omitted)
  LLAMA_CVEC_BIN     Path to llama-cvector-generator (defaults to searching PATH)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AXES_CFG = json.loads((ROOT / "axes.json").read_text(encoding="utf-8"))
PROMPTS_DIR = ROOT / "prompts"
VECTORS_DIR = ROOT / "vectors"


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract NLAVS basis steering vectors via llama-cvector-generator.")
    parser.add_argument("--model", default=os.environ.get("NLAVS_MODEL_PATH"), help="Path to target GGUF model")
    parser.add_argument(
        "--cvec-bin",
        default=os.environ.get("LLAMA_CVEC_BIN") or shutil.which("llama-cvector-generator"),
        help="Path to llama-cvector-generator binary",
    )
    parser.add_argument("--ngl", default="99", help="GPU layers to offload (default: 99)")
    parser.add_argument("--ctx", default="512", help="Context size for extraction (default: 512)")
    parser.add_argument("axes", nargs="*", help="Optional subset of axes to extract (default: all 11)")
    args = parser.parse_args()

    if not args.model:
        parser.error("Provide --model /path/to/model.gguf or set NLAVS_MODEL_PATH")
    if not args.cvec_bin:
        parser.error("llama-cvector-generator not found on PATH; pass --cvec-bin or set LLAMA_CVEC_BIN")

    only = args.axes or AXES_CFG["axes"]
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    VECTORS_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("GGML_VK_DISABLE_COOPMAT", "1")

    for axis in only:
        pairs = AXES_CFG["contrastive_pairs"][axis]
        pos_file = PROMPTS_DIR / f"{axis}_pos.txt"
        neg_file = PROMPTS_DIR / f"{axis}_neg.txt"
        out_file = VECTORS_DIR / f"{axis}.gguf"

        pos_file.write_text("\n".join(p for p, _ in pairs) + "\n", encoding="utf-8")
        neg_file.write_text("\n".join(n for _, n in pairs) + "\n", encoding="utf-8")

        print(f"=== Extracting axis '{axis}' ({len(pairs)} pairs) -> {out_file.name} ===", flush=True)
        t0 = time.time()
        cmd = [
            args.cvec_bin,
            "-m", args.model,
            "-ngl", str(args.ngl),
            "-fa", "on",
            "-c", str(args.ctx),
            "--positive-file", str(pos_file),
            "--negative-file", str(neg_file),
            "--method", "mean",
            "-o", str(out_file),
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        dt = time.time() - t0
        if res.returncode != 0 or not out_file.exists():
            print(f"FAILED ({dt:.1f}s):\n{res.stderr[-1500:]}\n{res.stdout[-500:]}", flush=True)
            sys.exit(res.returncode or 1)
        print(f"  OK in {dt:.1f}s ({out_file.stat().st_size / 1024.0:.1f} KB)", flush=True)

    print("All requested vectors extracted!", flush=True)


if __name__ == "__main__":
    main()
