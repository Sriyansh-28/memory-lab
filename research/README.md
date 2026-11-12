# memlab (research harness)

See the repository root `README.md` for the method, results and reproduction steps.

```bash
cd research
uv sync                      # core deps (Python 3.11)
uv sync --extra dense        # + sentence-transformers for dense retrieval
uv run pytest                # offline tests (fake LLM backend, hashing embedder)
uv run memlab simulate --config configs/smoke.yaml
```
