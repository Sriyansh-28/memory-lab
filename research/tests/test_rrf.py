"""Tests for BM25, Reciprocal Rank Fusion, and the four MemorySystem implementations."""

from __future__ import annotations

from memlab.config import MemoryConfig, SimConfig
from memlab.llm.fake import FakeLLM, default_fake_responder
from memlab.memory import ConsolidatedGraphMemory, EpisodicRAGMemory, FullHistoryMemory, NoMemory
from memlab.retrieval.dense import HashingEmbedder
from memlab.retrieval.rrf import rrf_fuse
from memlab.sim.session_writer import write_session
from memlab.sim.timeline import generate_ground_truth


def test_rrf_fuse_ranks_consensus_document_first() -> None:
    fused = rrf_fuse([[10, 20, 30], [20, 10, 40]], k=60)
    top_ids = [doc_id for doc_id, _ in fused]
    assert set(top_ids[:2]) == {10, 20}
    assert top_ids[2:] == [30, 40]


def test_all_four_memory_systems_share_interface_and_respect_budget() -> None:
    sim_cfg = SimConfig(n_personas=1, n_sessions=6, n_user_attributes=2, n_people=1, min_change_gap=2)
    mem_cfg = MemoryConfig(budget_tokens=300, rag_top_k=3)
    persona, timeline = generate_ground_truth(seed=1, index=0, cfg=sim_cfg)
    llm = FakeLLM(default_fake_responder)
    sessions = [write_session(llm, persona, tl_s, sim_cfg) for tl_s in timeline.sessions]

    systems = [
        NoMemory(),
        FullHistoryMemory(budget_tokens=mem_cfg.budget_tokens),
        EpisodicRAGMemory(mem_cfg, embedder=HashingEmbedder()),
        ConsolidatedGraphMemory(mem_cfg, extractor_llm=llm),
    ]
    for s in sessions:
        for sys in systems:
            sys.ingest_session(s)

    for sys in systems:
        ctx = sys.retrieve("What is my preferred time of day for meetings?")
        assert ctx.system == sys.name
        assert ctx.tokens <= mem_cfg.budget_tokens
