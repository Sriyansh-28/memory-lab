"""Provider registry. The provider is chosen by env var; keys are only ever read from the environment.

Env vars:
  LLM_PROVIDER   gemini | groq | openrouter | openai_compatible | fake
  LLM_MODEL      default model for all roles
  <ROLE>_PROVIDER / <ROLE>_MODEL   per-role overrides, ROLE in SIM, ANSWER, EXTRACT, JUDGE
  GEMINI_API_KEY / GROQ_API_KEY / OPENROUTER_API_KEY
  LOCAL_LLM_BASE_URL / LOCAL_LLM_API_KEY  (openai_compatible)
  LLM_RPM        optional requests-per-minute throttle
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from memlab.llm.base import LLM, TrackedLLM, UsageTracker
from memlab.llm.cache import CachedLLM

ROLES = ("SIM", "ANSWER", "EXTRACT", "JUDGE")


@dataclass(frozen=True)
class ProviderSpec:
    base_url: str | None  # None => read from base_url_env
    key_env: str | None
    base_url_env: str | None = None
    key_required: bool = True
    supports_seed: bool = True
    supports_json_mode: bool = True


PROVIDERS: dict[str, ProviderSpec] = {
    # Gemini via its OpenAI-compatible endpoint.
    "gemini": ProviderSpec(
        "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", supports_seed=False
    ),
    "groq": ProviderSpec("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ProviderSpec("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "openai_compatible": ProviderSpec(None, "LOCAL_LLM_API_KEY", base_url_env="LOCAL_LLM_BASE_URL", key_required=False),
}


class ConfigError(RuntimeError):
    pass


def provider_for_role(role: str) -> tuple[str, str]:
    role = role.upper()
    if role not in ROLES:
        raise ValueError(f"unknown role {role}")
    provider = os.environ.get(f"{role}_PROVIDER") or os.environ.get("LLM_PROVIDER")
    model = os.environ.get(f"{role}_MODEL") or os.environ.get("LLM_MODEL")
    if not provider:
        raise ConfigError("LLM_PROVIDER is not set (gemini | groq | openrouter | openai_compatible | fake)")
    if provider != "fake" and not model:
        raise ConfigError(f"no model configured for role {role}: set LLM_MODEL or {role}_MODEL")
    return provider, model or "fake"


def build_backend(provider: str, model: str) -> LLM:
    if provider == "fake":
        from memlab.llm.fake import FakeLLM, default_fake_responder

        return FakeLLM(default_fake_responder, model=model)
    spec = PROVIDERS.get(provider)
    if spec is None:
        raise ConfigError(f"unknown LLM_PROVIDER {provider!r}; choose from {sorted(PROVIDERS) + ['fake']}")
    base_url = spec.base_url or os.environ.get(spec.base_url_env or "", "")
    if not base_url:
        raise ConfigError(f"{spec.base_url_env} must be set for provider {provider}")
    key = os.environ.get(spec.key_env or "", "")
    if spec.key_required and not key:
        raise ConfigError(f"{spec.key_env} must be set for provider {provider}")
    from memlab.llm.openai_compat import OpenAICompatLLM

    rpm = float(os.environ["LLM_RPM"]) if os.environ.get("LLM_RPM") else None
    return OpenAICompatLLM(
        provider,
        model,
        base_url,
        key or "not-needed",
        supports_seed=spec.supports_seed,
        supports_json_mode=spec.supports_json_mode,
        rpm=rpm,
    )


def get_llm(role: str, cache_dir: str | Path, tracker: UsageTracker | None = None) -> LLM:
    """Build the cached, tracked LLM for a role (SIM | ANSWER | EXTRACT | JUDGE)."""
    provider, model = provider_for_role(role)
    llm: LLM = CachedLLM(build_backend(provider, model), Path(cache_dir) / provider)
    if tracker is not None:
        llm = TrackedLLM(llm, role, tracker)
    return llm


def any_role_is_fake() -> bool:
    out = False
    for role in ROLES:
        try:
            out |= provider_for_role(role)[0] == "fake"
        except ConfigError:
            pass
    return out
