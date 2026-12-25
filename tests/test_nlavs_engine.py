#!/usr/bin/env python3
"""Unit tests for the deterministic NLAVS math engine and action-sequence validator."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))

from nlavs_engine import (  # noqa: E402
    AXES,
    create_character_state,
    normalize_for_steering,
    record_event,
    step_state,
)
from run_nlavs import validate_physical_beat  # noqa: E402


class TestNLAVSEngine(unittest.TestCase):
    def test_non_canceling_conflicting_emotions(self) -> None:
        st = create_character_state("Test")
        record_event(st, "Huge betrayal", "Betrayal_Major", tags=["betrayal"])
        record_event(st, "Thoughtful warm gesture", "Warm_Care_Gesture", tags=["gift"])
        out = step_state(st, active_tags=["betrayal", "gift"], enable_noise=False)
        self.assertGreater(out["m_active_final"]["anger"], 2.0)
        self.assertGreater(out["m_active_final"]["gratitude"], 0.0)

    def test_hadamard_susceptibility_scales_perception(self) -> None:
        calm = create_character_state("Calm", susceptibility={"anger": 0.5})
        hot = create_character_state("Hot", susceptibility={"anger": 2.0})
        e_calm = record_event(calm, "Caught lying", "Lie_Caught_RedHanded")
        e_hot = record_event(hot, "Caught lying", "Lie_Caught_RedHanded")
        self.assertAlmostEqual(e_hot.v_processed["anger"], e_calm.v_processed["anger"] * 4.0)

    def test_decay_differentiates_petty_vs_betrayal(self) -> None:
        st = create_character_state(
            "Test",
            seed_memories=[
                {"summary": "Minor annoyance", "category": "Minor_Negative", "turn": 0, "tags": ["petty"]},
                {"summary": "Major betrayal", "category": "Betrayal_Major", "turn": 0, "tags": ["betrayal"]},
            ],
        )
        st.turn = 40
        out = step_state(st, active_tags=["petty", "betrayal"], enable_noise=False)
        by_cat = {c["category"]: c["d"] for c in out["contributions"]}
        self.assertLess(by_cat["Minor_Negative"], 0.05)
        self.assertGreater(by_cat["Betrayal_Major"], 0.9)

    def test_normalize_respects_l1_cap(self) -> None:
        extreme = {a: 10.0 for a in AXES}
        scales = normalize_for_steering(extreme, scale_per_unit=0.5, max_total_l1=1.6)
        self.assertLessEqual(sum(abs(v) for v in scales.values()), 1.601)

    def test_validator_blocks_person_contact_allows_objects(self) -> None:
        ok_obj, _ = validate_physical_beat("Slam palm onto the granite island and slide the iPad forward.")
        ok_person, note = validate_physical_beat("Grab her wrist and slam it against the island.")
        self.assertTrue(ok_obj)
        self.assertFalse(ok_person)
        self.assertIsNotNone(note)


if __name__ == "__main__":
    unittest.main()
