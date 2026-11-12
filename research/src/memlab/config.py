"""Experiment configuration (YAML -> pydantic). The resolved config is embedded in every output."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

SYSTEMS = ("none", "full_history", "episodic_rag", "consolidated_graph")
PROBE_TYPES = ("current_preference", "changed_preference", "stale_fact_avoidance", "alias_resolution")


class SimConfig(BaseModel):
    n_personas: int = Field(4, ge=1)
    n_sessions: int = Field(30, ge=4)
    n_user_attributes: int = Field(6, ge=1)
    n_people: int = Field(3, ge=1)
    attributes_per_person: int = Field(2, ge=1)
    change_fraction: float = Field(0.35, ge=0.0, le=1.0)
    double_change_fraction: float = Field(0.25, ge=0.0, le=1.0)
    distractor_fraction: float = Field(0.2, ge=0.0, le=0.9)
    min_change_gap: int = Field(3, ge=1)
    max_restates_per_version: int = Field(2, ge=0)
    turns_min: int = Field(6, ge=2)
    turns_max: int = Field(10, ge=2)
    start_date: str = "2026-01-05"
    temperature: float = 0.8
    max_tokens: int = 2048
    max_realization_attempts: int = Field(3, ge=1)


class MemoryConfig(BaseModel):
    budget_tokens: int = Field(4000, ge=200)
    rag_chunk_turns: int = Field(4, ge=1)
    rag_chunk_overlap: int = Field(1, ge=0)
    rag_top_k: int = Field(8, ge=1)
    rag_candidates: int = Field(50, ge=1)
    rrf_k: int = Field(60, ge=1)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    graph_include_history: bool = True
    graph_max_facts: int = Field(60, ge=1)
    extract_max_tokens: int = 2048


class ProbeConfig(BaseModel):
    checkpoints: list[int] = Field(default_factory=lambda: [-1])  # -1 => after the final session

    def resolved(self, n_sessions: int) -> list[int]:
        out = sorted({n_sessions if c == -1 else c for c in self.checkpoints})
        bad = [c for c in out if c < 1 or c > n_sessions]
        if bad:
            raise ValueError(f"checkpoints out of range 1..{n_sessions}: {bad}")
        return out


class AnswerConfig(BaseModel):
    temperature: float = 0.0
    max_tokens: int = 200


class ScoringConfig(BaseModel):
    judge_temperature: float = 0.0
    judge_max_tokens: int = 300
    judge_sample_size: int = 50
    judge_sample_seed: int = 12345


class ExperimentConfig(BaseModel):
    name: str
    publishable: bool = False  # smoke configs set false; `run --publish` refuses non-publishable configs
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])
    systems: list[str] = Field(default_factory=lambda: list(SYSTEMS))
    sim: SimConfig = Field(default_factory=SimConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    probes: ProbeConfig = Field(default_factory=ProbeConfig)
    answer: AnswerConfig = Field(default_factory=AnswerConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)

    @field_validator("systems")
    @classmethod
    def _known_systems(cls, v: list[str]) -> list[str]:
        unknown = [s for s in v if s not in SYSTEMS]
        if unknown:
            raise ValueError(f"unknown systems {unknown}; known: {SYSTEMS}")
        return v

    @field_validator("seeds")
    @classmethod
    def _unique_seeds(cls, v: list[int]) -> list[int]:
        if len(set(v)) != len(v) or not v:
            raise ValueError("seeds must be a non-empty list of unique ints")
        return v


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return ExperimentConfig.model_validate(data)
