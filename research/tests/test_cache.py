"""Unit tests for LLM disk caching, publish guards, and end-to-end smoke execution."""

from __future__ import annotations

from pathlib import Path

import pytest

from memlab.config import load_config
from memlab.llm.base import LLMResponse, Message
from memlab.llm.cache import CachedLLM
from memlab.retrieval.dense import HashingEmbedder
from memlab.run import PublishError, run_experiment


class _CountingBackend:
    provider = "counting"
    model = "m1"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages: list[Message], **_: object) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            text=f"call-{self.calls}",
            provider=self.provider,
            model=self.model,
            usage={"prompt_tokens": 5, "completion_tokens": 2},
        )


def test_disk_cache_hits_and_miss_on_seed_or_attempt(tmp_path: Path) -> None:
    backend = _CountingBackend()
    cached = CachedLLM(backend, tmp_path / "cache")
    msgs: list[Message] = [{"role": "user", "content": "hello"}]

    r1 = cached.complete(msgs, temperature=0.0, seed=1)
    assert r1.cached is False and backend.calls == 1

    r2 = cached.complete(msgs, temperature=0.0, seed=1)
    assert r2.cached is True and r2.text == r1.text and backend.calls == 1

    # Different seed -> cache miss
    r3 = cached.complete(msgs, temperature=0.0, seed=2)
    assert r3.cached is False and backend.calls == 2


def test_end_to_end_smoke_run_and_publish_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("LLM_MODEL", "fake")

    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_config(repo_root / "research" / "configs" / "smoke.yaml")

    # Refuses --publish on smoke config
    with pytest.raises(PublishError):
        run_experiment(cfg, repo_root=tmp_path, publish=True, embedder=HashingEmbedder())

    # Refuses --publish even if publishable=True when provider is fake
    cfg_pub = cfg.model_copy(update={"publishable": True})
    with pytest.raises(PublishError):
        run_experiment(cfg_pub, repo_root=tmp_path, publish=True, embedder=HashingEmbedder())

    # Non-published smoke run succeeds and writes summary + run artifacts under research/out/
    summary, summary_path = run_experiment(cfg, repo_root=tmp_path, publish=False, embedder=HashingEmbedder())
    assert summary_path.exists()
    assert not (tmp_path / "results" / "smoke.json").exists()
    assert summary["experiment"] == "smoke"
    assert set(summary["systems"]) == {"none", "full_history", "episodic_rag", "consolidated_graph"}
    assert len(summary["metrics"]) == 4 * 5  # 4 systems x (4 probe types + "all")

    # Consolidated graph should beat `none` on the deterministic fake smoke run
    by_sys = {m["system"]: m["mean"] for m in summary["metrics"] if m["probe_type"] == "all"}
    assert by_sys["consolidated_graph"] > by_sys["none"]
