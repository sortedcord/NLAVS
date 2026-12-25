#!/usr/bin/env python3
"""NLAVS (Non-Linear Affective Vector Space) deterministic state engine.

Implements:
- 11-axis OCC + PAD-style affective vector space
- Categorical event -> fixed V_raw mapping (no LLM scalar arithmetic)
- Personality Susceptibility Hadamard transform: V_processed = V_raw (*) S
- Time-based exponential decay d_i
- Attention weights w_i (0.1 dormant, 1.0 active) + Poisson intrusive-thought spikes nu_i(t)
- Ornstein-Uhlenbeck mean-reverting baseline drift M_baseline(t)
- Sparse stochastic cross-talk rotation matrix R_theta(t)
- Soft tanh / L1 clamping so downstream residual-stream steering never degenerates tokens
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AXES_CONFIG = json.loads((ROOT / "axes.json").read_text(encoding="utf-8"))
AXES: list[str] = AXES_CONFIG["axes"]
EVENT_CATEGORIES: dict = AXES_CONFIG["event_categories"]
CROSSTALK_PAIRS: list = AXES_CONFIG["crosstalk_pairs"]


def zero_vec() -> dict[str, float]:
    return {a: 0.0 for a in AXES}


@dataclass
class LedgerEntry:
    id: str
    turn: int
    summary: str
    category: str
    tags: list[str]
    half_life: float
    v_raw: dict[str, float]
    v_processed: dict[str, float]
    attention: float = 1.0


@dataclass
class PersonalityProfile:
    name: str
    m_default: dict[str, float]
    susceptibility: dict[str, float]
    ou_theta: float = 0.15
    ou_sigma: float = 0.12
    spike_lambda: float = 0.08
    spike_mu: float = 0.55
    spike_sigma: float = 0.22
    crosstalk_sigma_rad: float = 0.04


@dataclass
class NLAVSState:
    turn: int
    personality: PersonalityProfile
    m_baseline: dict[str, float]
    ledger: list[LedgerEntry] = field(default_factory=list)
    last_active_final: dict[str, float] = field(default_factory=zero_vec)
    last_intrusions: list[dict] = field(default_factory=list)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "NLAVSState":
        d = json.loads(path.read_text(encoding="utf-8"))
        d["personality"] = PersonalityProfile(**d["personality"])
        d["ledger"] = [LedgerEntry(**e) for e in d["ledger"]]
        return cls(**d)


def create_character_state(
    name: str,
    m_default: dict[str, float] | None = None,
    susceptibility: dict[str, float] | None = None,
    seed_memories: list[dict] | None = None,
    **noise_kwargs,
) -> NLAVSState:
    base = zero_vec()
    if m_default:
        base.update(m_default)
    susc = {a: 1.0 for a in AXES}
    if susceptibility:
        susc.update(susceptibility)
    prof = PersonalityProfile(name=name, m_default=base, susceptibility=susc, **noise_kwargs)
    state = NLAVSState(turn=0, personality=prof, m_baseline=dict(base))
    if seed_memories:
        for m in seed_memories:
            record_event(
                state,
                summary=m["summary"],
                category=m["category"],
                tags=m.get("tags", []),
                turn_override=m.get("turn", 0),
                attention=m.get("attention", 0.2),
                half_life_override=m.get("half_life"),
            )
    return state


def record_event(
    state: NLAVSState,
    summary: str,
    category: str,
    tags: list[str] | None = None,
    turn_override: int | None = None,
    attention: float = 1.0,
    half_life_override: float | None = None,
) -> LedgerEntry:
    if category not in EVENT_CATEGORIES:
        category = "Neutral"
    spec = EVENT_CATEGORIES[category]
    v_raw = {a: float(spec["v_raw"].get(a, 0.0)) for a in AXES}
    s = state.personality.susceptibility
    # Hadamard product: V_processed = V_raw (*) S
    v_proc = {a: round(v_raw[a] * s.get(a, 1.0), 4) for a in AXES}
    entry = LedgerEntry(
        id=f"E{len(state.ledger) + 1:03d}",
        turn=state.turn if turn_override is None else turn_override,
        summary=summary,
        category=category,
        tags=[t.lower() for t in (tags or [])],
        half_life=float(half_life_override if half_life_override is not None else spec["half_life"]),
        v_raw=v_raw,
        v_processed=v_proc,
        attention=attention,
    )
    state.ledger.append(entry)
    return entry


def step_state(
    state: NLAVSState,
    active_tags: list[str] | None = None,
    seed: int | None = None,
    enable_noise: bool = True,
    max_abs_axis: float = 10.0,
) -> dict:
    """Advance one turn and compute M_active_final(t)."""
    rng = random.Random(seed) if seed is not None else random.Random()
    state.turn += 1
    p = state.personality
    q_tags = {t.lower() for t in (active_tags or [])}

    # 1. Ornstein-Uhlenbeck mean-reverting baseline drift
    for a in AXES:
        drift = p.ou_theta * (p.m_default[a] - state.m_baseline[a])
        shock = rng.gauss(0.0, p.ou_sigma) if enable_noise else 0.0
        state.m_baseline[a] = round(max(-4.0, min(4.0, state.m_baseline[a] + drift + shock)), 4)

    # 2. Aggregate ledger entries with Decay d_i, Attention w_i, and Poisson intrusive spikes nu_i(t)
    m_active = {a: state.m_baseline[a] for a in AXES}
    intrusions: list[dict] = []
    contributions: list[dict] = []

    p_spike = 1.0 - math.exp(-p.spike_lambda) if enable_noise else 0.0
    for e in state.ledger:
        dt = max(0, state.turn - e.turn)
        decay = 0.5 ** (dt / max(1.0, e.half_life))

        # Active if tagged in the current stimulus or created this turn; otherwise dormant 0.1
        is_direct = (dt == 0) or bool(q_tags & set(e.tags))
        w = 1.0 if is_direct else 0.1

        nu = 0.0
        if (not is_direct) and enable_noise and rng.random() < p_spike:
            nu = max(0.0, rng.gauss(p.spike_mu, p.spike_sigma))
            intrusions.append({"id": e.id, "summary": e.summary, "nu": round(nu, 3), "decay": round(decay, 3)})

        eff_w = min(1.5, w + nu)
        e.attention = round(eff_w, 4)

        for a in AXES:
            m_active[a] += e.v_processed[a] * eff_w * decay
        contributions.append({"id": e.id, "category": e.category, "w": round(eff_w, 3), "d": round(decay, 3)})

    # 3. Sparse stochastic cross-talk rotation matrix R_theta(t) (Givens plane bleed)
    m_final = dict(m_active)
    rotations_applied: list[dict] = []
    for a1, a2, base_rad in CROSSTALK_PAIRS:
        theta = base_rad + (rng.gauss(0.0, p.crosstalk_sigma_rad) if enable_noise else 0.0)
        c, s_ = math.cos(theta), math.sin(theta)
        v1, v2 = m_final[a1], m_final[a2]
        m_final[a1] = c * v1 + s_ * v2
        m_final[a2] = -s_ * v1 + c * v2
        rotations_applied.append({"pair": f"{a1}<->{a2}", "theta_rad": round(theta, 4)})

    # 4. Soft tanh clamp to [-max_abs_axis, +max_abs_axis] so steering never blows up logits
    m_clamped = {a: round(max_abs_axis * math.tanh(m_final[a] / max_abs_axis), 4) for a in AXES}
    state.last_active_final = m_clamped
    state.last_intrusions = intrusions
    return {
        "turn": state.turn,
        "m_baseline": dict(state.m_baseline),
        "m_pre_rotation": {a: round(v, 4) for a, v in m_active.items()},
        "m_active_final": m_clamped,
        "intrusions": intrusions,
        "contributions": contributions,
        "rotations": rotations_applied,
    }


def normalize_for_steering(
    m_active_final: dict[str, float],
    scale_per_unit: float = 0.06,
    max_total_l1: float = 1.6,
) -> dict[str, float]:
    """Convert OCC/PAD state vector into safe llama.cpp control-vector scales."""
    raw_scales = {a: m_active_final[a] * scale_per_unit for a in AXES if abs(m_active_final[a]) >= 0.05}
    l1 = sum(abs(v) for v in raw_scales.values())
    if l1 > max_total_l1 and l1 > 0:
        factor = max_total_l1 / l1
        return {a: round(v * factor, 4) for a, v in raw_scales.items()}
    return {a: round(v, 4) for a, v in raw_scales.items()}


if __name__ == "__main__":
    st = create_character_state(
        "Alex",
        m_default={"dominance": 0.6, "social_drive": -0.2, "pride": 0.4},
        susceptibility={"anger": 1.5, "distress": 1.2, "gratitude": 0.7, "social_drive": 0.7},
        seed_memories=[
            {"summary": "Collaborated smoothly on the spring prototype milestone", "category": "Minor_Positive", "tags": ["prototype", "workshop"], "turn": -150},
            {"summary": "Discovered partner hid critical budget shortfall before client sign-off", "category": "Betrayal_Major", "tags": ["budget", "contract", "client"], "turn": 0},
        ],
    )
    out = step_state(st, active_tags=["budget", "client"], seed=42)
    print("M_active_final:", json.dumps(out["m_active_final"], indent=2))
    print("Steering scales:", json.dumps(normalize_for_steering(out["m_active_final"]), indent=2))
