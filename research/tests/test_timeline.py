"""Tests for ground-truth persona/timeline determinism, constraints, and probe generation."""

from __future__ import annotations

from memlab.config import SimConfig
from memlab.llm.fake import FakeLLM, default_fake_responder
from memlab.probes import generate_probes
from memlab.sim.catalog import ATTRIBUTES
from memlab.sim.session_writer import write_session
from memlab.sim.timeline import generate_ground_truth
from memlab.textmatch import contains_form


def test_catalog_surface_forms_are_disjoint_within_attribute() -> None:
    for attr in ATTRIBUTES.values():
        for val_a, forms_a in attr.values.items():
            for val_b, forms_b in attr.values.items():
                if val_a == val_b:
                    continue
                for fa in forms_a:
                    for fb in forms_b:
                        assert not contains_form(fa, fb), (
                            f"attribute {attr.key}: form {fb!r} ({val_b}) matches inside {fa!r} ({val_a})"
                        )


def test_ground_truth_is_deterministic_and_respects_change_gaps() -> None:
    cfg = SimConfig(n_personas=2, n_sessions=20, min_change_gap=3)
    p1, tl1 = generate_ground_truth(seed=42, index=0, cfg=cfg)
    p2, tl2 = generate_ground_truth(seed=42, index=0, cfg=cfg)
    assert p1.model_dump() == p2.model_dump()
    assert tl1.model_dump() == tl2.model_dump()

    for f in p1.facts:
        if f.supersedes:
            prev = p1.fact(f.supersedes)
            assert f.valid_from_session - prev.valid_from_session >= cfg.min_change_gap
            assert prev.valid_to_session == f.valid_from_session
            assert prev.superseded_by == f.fact_id


def test_fake_session_writer_realizes_events_and_generates_all_four_probe_types() -> None:
    cfg = SimConfig(
        n_personas=1,
        n_sessions=16,
        n_user_attributes=4,
        n_people=2,
        attributes_per_person=2,
        change_fraction=0.5,
        min_change_gap=2,
    )
    persona, timeline = generate_ground_truth(seed=7, index=0, cfg=cfg)
    llm = FakeLLM(default_fake_responder)
    sessions = [write_session(llm, persona, tl_s, cfg) for tl_s in timeline.sessions]

    for s in sessions:
        assert all(s.realization.values()), f"unrealized event in {s.session_id}: {s.realization_notes}"

    probes, excluded = generate_probes(persona, timeline, sessions)
    assert not [e for e in excluded if e.reason.startswith("unrealized_fact")]
    by_type = {
        t: [p for p in probes if p.type == t]
        for t in (
            "current_preference",
            "changed_preference",
            "stale_fact_avoidance",
            "alias_resolution",
        )
    }
    for t, items in by_type.items():
        assert items, f"expected at least one probe of type {t}"
    for p in by_type["alias_resolution"]:
        assert p.gold.alias_in_question not in p.gold.mention_aliases
