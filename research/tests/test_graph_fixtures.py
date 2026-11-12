"""Runs the cross-language graph operation fixtures (`fixtures/graph_ops/*.json`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from memlab.memory.graph import apply_extraction
from memlab.schemas import Extraction, GraphState

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "graph_ops"


@pytest.mark.parametrize("fixture_path", sorted(FIXTURES_DIR.glob("*.json")), ids=lambda p: p.stem)
def test_shared_graph_fixtures(fixture_path: Path) -> None:
    case = json.loads(fixture_path.read_text(encoding="utf-8"))
    state = GraphState()
    for step in case["steps"]:
        extraction = Extraction.model_validate(step["extraction"])
        apply_extraction(state, extraction, session_id=step["session_id"], timestamp=step["timestamp"])

    dumped = state.model_dump(by_alias=True)
    expected = case["expected"]
    assert dumped["entities"] == expected["entities"]
    assert dumped["facts"] == expected["facts"]
    assert dumped["merges"] == expected["merges"]
    assert dumped["redirects"] == expected["redirects"]
