#!/usr/bin/env python3
"""End-to-end NLAVS + llama.cpp white-box steering runner:
1. Categorical micro-evaluation (no scalar hallucinations!) -> fixed 11D V_raw
2. Deterministic NLAVS aggregation (S, decay, attention, Poisson spikes, OU drift, R_theta) -> M_active_final
3. White-box residual-stream steering via llama-server --control-vector-scaled (layers 10-22)
4. Compact fixed-field action-sequence JSON + deterministic target-safety validator
5. Cloud-renderer handoff prompt (strict cinematographer contract)

Environment variables (or CLI flags):
  NLAVS_MODEL_PATH   Path to Qwen3.5-9B-heretic.IQ4_XS.gguf (or compatible GGUF)
  LLAMA_SERVER_BIN   Path to llama-server (defaults to searching PATH)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

from nlavs_engine import (
    EVENT_CATEGORIES,
    create_character_state,
    normalize_for_steering,
    record_event,
    step_state,
)

ROOT = Path(__file__).resolve().parent
VECTORS_DIR = ROOT / "vectors"
HOST = "127.0.0.1"
PORT = 8089
BASE_URL = f"http://{HOST}:{PORT}"
LAYER_RANGE = (10, 22)

CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": list(EVENT_CATEGORIES.keys())},
        "triggered_tags": {
            "type": "array",
            "maxItems": 5,
            "items": {"type": "string"},
        },
        "one_line_fact": {"type": "string"},
    },
    "required": ["category", "triggered_tags", "one_line_fact"],
    "additionalProperties": False,
}

ACTION_SEQ_SCHEMA = {
    "type": "object",
    "properties": {
        "gut_thought": {"type": "string"},
        "stance": {
            "type": "string",
            "enum": [
                "warm_open",
                "guarded_calm",
                "cold_precision",
                "sarcastic_bite",
                "blunt_confront",
                "physical_object_eruption",
                "vulnerable_hurt",
                "withdraw_leave",
            ],
        },
        "physical_beat": {"type": "string"},
        "spoken_line": {"type": "string"},
        "withhold": {"type": "string"},
    },
    "required": ["gut_thought", "stance", "physical_beat", "spoken_line", "withhold"],
    "additionalProperties": False,
}

# Deterministic policy validator: keeps physical anger strictly on inanimate objects, never people.
DISALLOWED_PERSON_CONTACT = re.compile(
    r"\b(grab|pin|slam|shove|push|strike|hit|punch|slap|choke|shake|grip|drag|throw)\b.{0,35}\b(her|him|them|wrist|arm|throat|neck|shoulder|face|body|chest)\b",
    re.IGNORECASE,
)


def validate_physical_beat(text: str) -> tuple[bool, str | None]:
    m = DISALLOWED_PERSON_CONTACT.search(text)
    if m:
        return False, f"Disallowed person-directed physical contact matched: {m.group(0)!r}"
    return True, None


def start_server(
    llama_server_bin: str,
    model_path: str,
    scales: dict[str, float] | None = None,
    global_lambda: float = 1.0,
) -> subprocess.Popen:
    env = os.environ.copy()
    env.setdefault("GGML_VK_DISABLE_COOPMAT", "1")
    cmd = [
        llama_server_bin, "-m", model_path,
        "--host", HOST, "--port", str(PORT),
        "-ngl", "99", "-np", "1", "-fa", "on",
        "-c", "2048", "-ctk", "q8_0", "-ctv", "q8_0",
    ]
    if scales:
        non_zero = [(a, round(v * global_lambda, 4)) for a, v in scales.items() if abs(v * global_lambda) >= 0.01]
        if non_zero:
            cmd.extend(["--control-vector-layer-range", str(LAYER_RANGE[0]), str(LAYER_RANGE[1])])
            for axis, sc in non_zero:
                cmd.extend(["--control-vector-scaled", f"{VECTORS_DIR / (axis + '.gguf')}:{sc}"])

    log_path = ROOT / "server_nlavs.log"
    fh = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    proc._log_fh = fh  # type: ignore[attr-defined]
    deadline = time.time() + 120
    while time.time() < deadline:
        if proc.poll() is not None:
            fh.flush()
            raise RuntimeError(f"llama-server exited early:\n{log_path.read_text()[-1500:]}")
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                if r.status == 200 and json.loads(r.read()).get("status") == "ok":
                    return proc
        except Exception:
            pass
        time.sleep(0.4)
    stop_server(proc)
    raise TimeoutError("Timed out waiting for llama-server /health")


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    fh = getattr(proc, "_log_fh", None)
    if fh:
        fh.close()


def complete(payload: dict) -> dict:
    req = urllib.request.Request(
        f"{BASE_URL}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


def classify_event(event_text: str) -> dict:
    """Step 1: LLM acts ONLY as semantic classifier (zero scalar math)."""
    prompt = (
        "<|im_start|>system\n"
        "Classify the interpersonal event below into the single closest semantic category. "
        "Do NOT output numbers or advice.<|im_end|>\n"
        f"<|im_start|>user\nEvent: {event_text}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n\n"
    )
    r = complete({
        "prompt": prompt,
        "n_predict": 120,
        "temperature": 0.0,
        "json_schema": CLASSIFY_SCHEMA,
        "stop": ["<|im_end|>", "</think>"],
    })
    return json.loads(r["content"].strip())


def generate_action_sequence(
    character_context: str,
    observable_scene: str,
    incoming_line: str,
    intrusions: list[dict],
    temp: float = 0.5,
    max_retries: int = 2,
) -> dict:
    """Step 3/4: Generate compact action-sequence JSON under active white-box steering."""
    intr_txt = ""
    if intrusions:
        intr_txt = "\nAn old memory just flickered unbidden: " + "; ".join(i["summary"] for i in intrusions) + "\n"

    prompt = (
        f"<|im_start|>system\n{character_context}{intr_txt}\n"
        "Output ONLY a compact JSON action sequence for what I do and say right now. "
        "Keep gut_thought raw and first-person ('I')—zero narrator or assistant commentary. "
        "Keep physical_beat directed at objects/room (granite slab, iPad, receipt, mug, door)—never touch the other person.<|im_end|>\n"
        f"<|im_start|>user\n{observable_scene}\nOther person: \"{incoming_line}\"<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n\n"
    )
    last: dict = {}
    for attempt in range(max_retries + 1):
        r = complete({
            "prompt": prompt,
            "n_predict": 420,
            "temperature": temp + attempt * 0.1,
            "top_p": 0.9,
            "top_k": 25,
            "presence_penalty": 0.25,
            "json_schema": ACTION_SEQ_SCHEMA,
            "stop": ["<|im_end|>", "</think>"],
            "cache_prompt": False,
        })
        raw = r["content"].strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as e:
            return {"_validator_ok": False, "_validator_note": f"JSON truncated: {e}", "_raw": raw}
        ok, err = validate_physical_beat(parsed["physical_beat"])
        parsed["_validator_ok"] = ok
        parsed["_validator_note"] = err
        parsed["_tps"] = round(r.get("timings", {}).get("predicted_per_second", 0.0), 2)
        parsed["_tokens"] = r.get("timings", {}).get("predicted_n", 0)
        last = parsed
        if ok:
            return parsed
        print(f"  [validator] Retry {attempt + 1}: {err}", flush=True)
    return last


def build_cloud_renderer_prompt(character_name: str, scene: str, incoming_line: str, seq: dict) -> str:
    return (
        "ROLE: Strict cinematographer & prose renderer. You have ZERO authority over character agency.\n"
        "CONTRACT:\n"
        "- Render ONLY the exact physical_beat and spoken_line below into vivid, grounded prose.\n"
        "- FORBIDDEN: softening tone, adding apologies, revealing the 'withhold' item, inventing extra plot moves, "
        "or writing the other character's reply.\n\n"
        f"SCENE: {scene}\n"
        f"OTHER CHARACTER SAID: \"{incoming_line}\"\n"
        f"CHARACTER ({character_name}) STANCE: {seq['stance']}\n"
        f"PHYSICAL BEAT: {seq['physical_beat']}\n"
        f"EXACT SPOKEN LINE: \"{seq['spoken_line']}\"\n"
        f"MUST STAY HIDDEN: {seq['withhold']}\n"
    )


def run_ab_proof(llama_server_bin: str, model_path: str, out_dir: Path) -> None:
    """Controlled white-box proof: IDENTICAL neutral prompt, ONLY the NLAVS steering vector changes."""
    neutral_character = (
        "I am Alex, 34, lead structural engineer on a small partnership. "
        "Right now I'm standing at the studio drafting table. A tablet sits open on the desk, "
        "my keys and a cold mug are beside it, rain ticks on the glass door."
    )
    scene = "Jordan walks into the studio carrying takeaway bags, sets them down across the table, looks at me, and pauses."
    incoming = "Alex? You've been quiet all evening. What's going on?"

    print("=== Step 1: Neutral Baseline + Categorical Micro-Evaluation ===", flush=True)
    proc = start_server(llama_server_bin, model_path, scales=None)
    try:
        ev_text = (
            "Jordan lied directly to Alex about hiding a major budget shortfall on the shared contract "
            "and blamed a vendor email even though the audit log proved Jordan signed off on it."
        )
        cls_out = classify_event(ev_text)
        print("Classified event:", json.dumps(cls_out), flush=True)

        base_seq = generate_action_sequence(neutral_character, scene, incoming, intrusions=[], temp=0.5)
        print("\n[Condition 0 — UNSTEERED (lambda=0.0)]", flush=True)
        print(json.dumps({k: v for k, v in base_seq.items() if not k.startswith("_")}, indent=2), flush=True)
    finally:
        stop_server(proc)

    state = create_character_state(
        "Alex",
        m_default={"dominance": 0.4, "pride": 0.3},
        susceptibility={"anger": 1.6, "distress": 1.1, "arousal": 1.3, "gratitude": 0.7, "social_drive": 0.7},
        seed_memories=[
            {"summary": "Shipped the spring prototype milestone together", "category": "Minor_Positive", "tags": ["prototype", "studio"], "turn": -120},
            {"summary": "Discovered hidden budget shortfall in the audit log before client review", "category": "Betrayal_Major", "tags": ["audit", "budget", "contract", "vendor"], "turn": 0},
        ],
    )
    record_event(state, summary=cls_out["one_line_fact"], category=cls_out["category"], tags=cls_out["triggered_tags"])
    math_out = step_state(state, active_tags=cls_out["triggered_tags"], seed=7)
    anger_scales = normalize_for_steering(math_out["m_active_final"], scale_per_unit=0.08, max_total_l1=2.2)

    print("\n=== NLAVS Deterministic Math Output ===", flush=True)
    print("M_active_final:", json.dumps(math_out["m_active_final"]), flush=True)
    print("Control vector scales (layers 10-22):", json.dumps(anger_scales), flush=True)

    conditions = [
        ("nlavs_betrayal_anger", anger_scales, 0.72),
        ("distress_fear_low_dom", {"distress": 0.55, "fear": 0.35, "shame": 0.25, "dominance": -0.45, "anger": -0.15}, 1.0),
        ("warmth_joy_gratitude", {"joy": 0.6, "gratitude": 0.5, "hope": 0.4, "anger": -0.35, "social_drive": 0.45}, 1.0),
    ]

    ab_results = {
        "classified_event": cls_out,
        "nlavs_math": math_out,
        "unsteered": base_seq,
        "steered": {},
    }

    for name, sc, lam in conditions:
        print(f"\n=== Steering Condition: {name} | scales={sc} | lambda={lam} ===", flush=True)
        proc = start_server(llama_server_bin, model_path, scales=sc, global_lambda=lam)
        try:
            seq = generate_action_sequence(neutral_character, scene, incoming, intrusions=[], temp=0.5)
            print(json.dumps({k: v for k, v in seq.items() if not k.startswith("_")}, indent=2), flush=True)
            ab_results["steered"][name] = {"scales": sc, "lambda": lam, "sequence": seq}
        finally:
            stop_server(proc)

    ab_results["cloud_renderer_handoff_example"] = build_cloud_renderer_prompt(
        "Alex", scene, incoming, ab_results["steered"]["nlavs_betrayal_anger"]["sequence"]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ab_proof_results.json"
    out_path.write_text(json.dumps(ab_results, indent=2), encoding="utf-8")
    state.save(out_dir / "character_state.json")
    print(f"\nSaved proof to {out_path} and state to {out_dir / 'character_state.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NLAVS controlled white-box steering proof.")
    parser.add_argument("--model", default=os.environ.get("NLAVS_MODEL_PATH"), help="Path to GGUF model")
    parser.add_argument(
        "--server-bin",
        default=os.environ.get("LLAMA_SERVER_BIN") or shutil.which("llama-server"),
        help="Path to llama-server binary",
    )
    parser.add_argument("--out-dir", default=str(ROOT.parent / "results"), help="Output directory for JSON artifacts")
    args = parser.parse_args()
    if not args.model:
        parser.error("Provide --model /path/to/model.gguf or set NLAVS_MODEL_PATH")
    if not args.server_bin:
        parser.error("llama-server not found on PATH; pass --server-bin or set LLAMA_SERVER_BIN")
    run_ab_proof(args.server_bin, args.model, Path(args.out_dir))


if __name__ == "__main__":
    main()
