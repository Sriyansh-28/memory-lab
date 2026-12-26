# memory-lab

**Does an assistant with consolidated entity-graph memory answer better than simpler baselines when a user's preferences change over time?**

`memory-lab` is a monorepo containing:
1. **`/research`** (Python 3.11): a seeded multi-session user simulator, four memory systems behind a single `ingest_session / retrieve(query)` interface, a four-category probe generator, a deterministic-first + LLM-judge evaluator with a 50-judgment human audit workflow, and paired non-parametric statistical tests.
2. **`/web`** (Next.js 15 App Router, TypeScript strict, Tailwind CSS, Recharts): a stateless, Vercel-safe web application that renders evaluation charts from `/results/*.json` at build time and provides an interactive browser-state (`/demo`) chat + memory inspector.
3. **`/results`**: committed JSON outputs produced by `/research` and read by `/web` at build time.
4. **`/fixtures/graph_ops`**: shared cross-language test fixtures executed by both `pytest` (Python) and `vitest` (TypeScript) to guarantee identical entity resolution, alias merging, and fact supersession semantics.

---

## Repository Layout

```text
.
├── README.md
├── .env.example
├── .gitignore
├── fixtures/
│   └── graph_ops/                  # Shared JSON test cases run by both pytest and vitest
├── research/                       # Python 3.11 evaluation harness (local / GPU box only)
│   ├── pyproject.toml
│   ├── configs/
│   │   ├── default.yaml            # Main multi-seed experiment config (publishable: true)
│   │   └── smoke.yaml              # Cheap end-to-end check (publishable: false)
│   ├── src/memlab/
│   │   ├── cli.py                  # `memlab simulate | run | sample-judgments | agreement | report`
│   │   ├── config.py               # Pydantic config models
│   │   ├── schemas.py              # Ground-truth, probe, and shared GraphState schemas
│   │   ├── llm/                    # Provider abstraction (gemini | groq | openrouter | openai_compatible) + disk cache
│   │   ├── sim/                    # Seeded persona/timeline generator, LLM session writer, realization & leak verifier
│   │   ├── retrieval/              # BM25 (rank-bm25), dense embeddings (sentence-transformers), and RRF (k=60)
│   │   ├── memory/                 # none, full_history, episodic_rag, consolidated_graph (NetworkX)
│   │   ├── probes/                 # Probe generator across 4 categories + unrealized-fact exclusion tracking
│   │   ├── answer.py               # Shared answerer prompt across all memory systems
│   │   ├── scoring/                # Deterministic surface-form matcher, LLM judge fallback, 50-sample CSV, Cohen's kappa
│   │   ├── stats.py                # Per-seed accuracy (mean/std) + paired Wilcoxon signed-rank + Holm adjustment
│   │   └── run.py                  # End-to-end orchestrator + `--publish` safety guard
│   └── tests/                      # pytest suite (alias merging, supersession, fixtures, RRF, matcher, stats, cache)
├── results/                        # Committed JSON outputs from `memlab run --publish`
└── web/                            # Next.js 15 Vercel project (Root Directory = web)
    ├── vercel.json
    ├── scripts/sync-results.mjs    # Prebuild sync from ../results/*.json -> generated/results.json
    ├── app/                        # /, /results, /demo, /method, /api/chat, /api/consolidate
    ├── components/                 # ResultsView (Recharts + ErrorBar), DemoWorkspace, NavBar, ThemeToggle
    ├── lib/                        # TypeScript BM25, graph port, Zod schemas, rate limiter, LLM client
    └── tests/                      # vitest suite (graph fixture parity, BM25 ranking, API guards)
```

---

## Method

### 1. Seeded Ground-Truth Personas & Timelines
From an integer seed alone (no LLM calls), `memlab.sim.timeline.generate_ground_truth` generates:
- A user profile and a set of people in the user's life, each with multiple aliases (`relation_aliases` like `"my sister"`, `name_aliases` like `"Priya"` and `"Pri"`, and a pronoun).
- Single-valued attribute chains for both the user (e.g., `meeting_time`, `diet`, `drink`, `commute`) and each person (e.g., `cuisine`, `city`, `job`, `hobby`, `allergy`).
- A 30-session timeline scheduling `introduce`, `restate`, `change` (where a configurable fraction of attributes change once or twice with a minimum session gap), `alias_bridge` (explicitly linking two aliases of the same person in one turn before any alias probe), and distractor sessions.

### 2. LLM Session Generation & Realization Verification
For each session $k$, `write_session` prompts the simulator LLM with **only** the events scheduled for session $k$ (never future events, preventing temporal leakage). Afterwards, `check_session` verifies deterministically that:
1. Every planted fact's surface form and scripted alias appear in a user turn.
2. Both aliases of an `alias_bridge` event appear together in a user turn.
3. No unscripted aliases of any person leaked into the transcript.

Failed sessions are retried up to `max_realization_attempts` (default 3) with targeted feedback. If a fact remains unrealized, any probe depending on it is excluded and recorded in `excluded_probes`.

### 3. Four Memory Systems Under an Equal Token Budget
All four systems implement `MemorySystem` (`ingest_session(session)`, `retrieve(query) -> MemoryContext`) and share the exact same token budget (`memory.budget_tokens`, default `4000`) and answerer prompt:
- **`none`**: returns an empty memory context.
- **`full_history`**: retains raw past sessions (newest sessions selected first until the token budget is reached, then rendered chronologically).
- **`episodic_rag`**: splits sessions into timestamped 4-turn windows (overlap 1) and retrieves top-$k$ chunks using Okapi BM25 + dense embeddings (`BAAI/bge-small-en-v1.5`) fused via Reciprocal Rank Fusion ($\text{RRF}, k=60$).
- **`consolidated_graph`**: after each session, extracts entities, alias links, and facts into a NetworkX `MultiDiGraph`. Deterministic rules (`resolve.py`, `supersede.py`) union-merge nodes connected by an alias link (re-pointing existing facts and reconciling conflicts by recency) and mark contradicted single-cardinality facts as `superseded` with `valid_from`, `valid_to`, and `superseded_by`. Recency follows session timestamps, not processing order; predicates outside the vocabulary accumulate instead of overwriting; and people who only share a role alias (`"my coworker"`) are merged only if their names are compatible. Retrieval matches entities mentioned in the query (across all known aliases) and formats `[CURRENT]` and `[SUPERSEDED]` facts ordered by recency.

> **Note on `/demo` vs. `/research` retrieval:** The interactive web demo (`/demo` and `POST /api/chat`) runs in a stateless serverless environment and uses dependency-free Okapi BM25 in TypeScript for episode retrieval alongside the consolidated entity graph. The Python `/research` harness evaluates hybrid BM25 + dense embeddings fused with RRF for `episodic_rag`.

### 4. Four Probe Categories
Probes are generated purely from ground truth (`memlab.probes.generate_probes`):
- **`current_preference`**: asks about a planted fact that never changed.
- **`changed_preference`**: asks directly about a fact that changed mid-timeline (must answer with the new value).
- **`stale_fact_avoidance`**: frames a practical task where applying the superseded value is an error.
- **`alias_resolution`**: asks about a person fact using an alias $B$ that was bridged to the original mention alias $A$, where $B$ itself was never used when stating the fact.

### 5. Scoring & Statistical Testing
1. **Deterministic Matching First:** `deterministic_match` checks acceptable (`gold.accept`) and rejected/stale (`gold.reject`, `gold.stale`) surface forms with word boundaries and negation/historical-contrast detection, returning `CORRECT`, `INCORRECT`, or `UNDECIDED`.
2. **LLM Judge Fallback & 50-Sample Audit:** Only `UNDECIDED` answers are sent to the LLM judge. Every judge call is logged to `judge_decisions.jsonl`, and up to 50 randomly sampled judgments are exported to `judge_sample_50.csv` for manual human labeling. Running `memlab agreement` computes percent agreement and Cohen's $\kappa$ and writes them into the summary JSON.
3. **Paired Wilcoxon Signed-Rank Tests:** Accuracy is pooled per seed (mean and sample standard deviation, `ddof=1`). Pairwise system comparisons use two-sided Wilcoxon signed-rank tests (`zero_method="pratt"`) paired on `(seed, persona_id)` units, with Holm step-down multiple-testing correction (`p_holm`) and rank-biserial correlation. Comparisons with fewer than 6 paired units (`n_pairs < 6`) are flagged as `underpowered`.

---

## Results

Published summary in [`results/main.json`](file:///e:/Resumes/Microsoft/Research%20Intern/results/main.json) (`run_id`: `main_20261112T191824Z`, 2 personas × 30 sessions = 60 simulated multi-turn conversations, 40 probes × 4 systems = 160 system evaluations, `4000`-token memory budget, `BAAI/bge-small-en-v1.5` dense embeddings):

| System | `current_preference` ($n=16$) | `changed_preference` ($n=8$) | `stale_fact_avoidance` ($n=8$) | `alias_resolution` ($n=8$) | **Overall (`all`, $n=40$)** |
|---|---:|---:|---:|---:|---:|
| `none` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **0.0000** |
| `full_history` | 0.3750 | 0.8750 | 1.0000 | 0.6250 | **0.6500** |
| `episodic_rag` | **0.9375** | 0.8750 | 0.7500 | 0.3750 | **0.7750** |
| `consolidated_graph` | 0.8750 | **1.0000** | **1.0000** | **0.8750** | **0.9250** |

> These numbers were produced at commit `c33861c`, before later changes to the graph's entity-merge, supersession and extraction-prompt rules. Re-run the harness to measure the current code.

### Key Findings from the Harness Run
1. **Overall accuracy:** `consolidated_graph` achieves the highest overall accuracy (**92.5%**), followed by `episodic_rag` (**77.5%**), `full_history` (**65.0%**), and `none` (**0.0%**).
2. **Where `consolidated_graph` wins:**
   - **Alias resolution (`87.5%` vs. `37.5%` for `episodic_rag`):** When a query asks about an entity using a secondary alias (`"Jessica"`) after an earlier alias bridge (`"my partner, Jessica"`), `episodic_rag` often misses chunks that only mention `"my partner"`, whereas `consolidated_graph` union-merges both aliases onto one canonical node.
   - **Changed preferences & stale fact avoidance (`100.0%` vs. `75.0%` for `episodic_rag`):** `episodic_rag` retrieves both the old and new preference chunks without explicit supersession metadata, whereas `consolidated_graph` explicitly labels superseded edges `[SUPERSEDED]`.
   - **Long-horizon retention vs. `full_history` (`87.5%` vs. `37.5%` on `current_preference`):** Under a 4,000-token memory budget, `full_history` retains the newest sessions first and drops early sessions (`1–12`), losing early static preferences that were never restated.
3. **Where `episodic_rag` beats `consolidated_graph` (negative result on static preferences):**
   - On `current_preference`, `episodic_rag` (**93.75%**) slightly outperforms `consolidated_graph` (**87.50%**) because hybrid BM25 + dense retrieval surfaces the raw conversation turn directly, whereas `consolidated_graph` depends on the LLM extractor emitting the exact structured fact during session ingestion.
4. **Statistical power note:** With 2 completed persona units (`n_pairs = 2 < 6`), all pairwise Wilcoxon comparisons are explicitly flagged `"underpowered": true` in `results/main.json` (`p_value = 0.1797`, `rank_biserial = 1.0`). To expand the run to additional personas/seeds as API quota refreshes, run:

```bash
cd research
uv run --no-sync memlab run --config configs/default.yaml --publish
uv run --no-sync memlab report --summary ../results/main.json
```

---

## Limitations & Threats to Validity

1. **A simulated user is not a user study:** Sessions are written by an LLM following a scripted timeline over a finite attribute catalog. Real users express preferences indirectly, contradict themselves ambiguously, and shift topics in ways a scripted simulator does not capture.
2. **LLM-as-a-judge biases:** While deterministic matching resolves most answers, cases routed to the LLM judge remain susceptible to verbosity and self-preference bias (mitigated by configuring `JUDGE_PROVIDER` / `JUDGE_MODEL` from a different model family than `ANSWER_MODEL`). After labeling `judge_sample_50.csv` and running `memlab agreement`, report the human–judge percent agreement and Cohen's $\kappa$ both here and on `/results` and `/method`.
3. **Small persona sets and statistical power:** Default runs use a modest number of seeds and personas to keep token spend practical. Two-sided exact Wilcoxon signed-rank tests cannot reach $p < 0.05$ when `n_pairs < 6`; any such comparison is flagged as `underpowered`.
4. **Shared-author bias in the graph predicate vocabulary:** Although `consolidated_graph` never imports the simulator catalog, its canonical predicate list (`prefers_meeting_time`, `favorite_cuisine`, etc.) was designed by the same author. Open-domain conversations with arbitrary predicates may suffer higher extraction recall loss in graph consolidation than in raw `full_history` or `episodic_rag`.

---

## How to Reproduce

### 1. Python Research Harness (`/research`)

Requires Python 3.11 managed via [`uv`](https://docs.astral.sh/uv/).

```bash
cd research

# Install core dependencies + dev tools (pytest, ruff)
uv sync --python 3.11

# Install sentence-transformers for dense retrieval in episodic_rag
uv sync --python 3.11 --extra dense

# Run the offline unit test suite (37 tests: alias merging, supersession, shared fixtures, RRF, matcher, stats, cache)
uv run pytest
uv run ruff check src tests
```

#### Running an Experiment with a Real LLM Provider

Configure your environment variables (see `.env.example`):

```bash
export LLM_PROVIDER=gemini                 # gemini | groq | openrouter | openai_compatible
export LLM_MODEL=gemini-3.5-flash
export GEMINI_API_KEY="your-key-here"
```

Run a cheap smoke check first (writes to `research/out/smoke/`, gitignored):

```bash
uv run memlab run --config configs/smoke.yaml
```

Run the main evaluation and publish the summary to `/results/main.json`:

```bash
uv run memlab run --config configs/default.yaml --publish
uv run memlab report --summary ../results/main.json
```

#### Auditing the LLM Judge (50-Sample Hand Labeling)

1. Open `results/runs/<run_id>/judge_sample_50.csv` and fill in the `human_label` column with `CORRECT` or `INCORRECT` for each row.
2. Compute percent agreement and Cohen's $\kappa$ and write the result into `results/main.json`:

```bash
uv run memlab agreement \
  --csv ../results/runs/<run_id>/judge_sample_50.csv \
  --summary ../results/main.json
```

### 2. Next.js Web Application (`/web`)

```bash
cd web
npm install

# Run Vitest unit tests (cross-language graph fixture parity, BM25, rate limiter, API guards)
npm test

# Build for production (automatically runs scripts/sync-results.mjs first)
npm run build

# Start local dev server on http://localhost:3000
npm run dev
```

---

## Deploying `/web` on Vercel

1. **Import Repository:** Import the Git repository into Vercel.
2. **Root Directory:** Set **Root Directory** to `web` (Framework Preset: **Next.js**).
3. **Include Files Outside Root Directory:** Ensure **"Include files outside the Root Directory in the Build Step"** is enabled in Vercel Project Settings → General (enabled by default for new projects) so `web/scripts/sync-results.mjs` can read `../results/*.json` at build time.
4. **Environment Variables (Server-Side Only):** Add the following in Vercel Project Settings → Environment Variables:
   - `LLM_PROVIDER`: `gemini` | `groq` | `openrouter` | `openai_compatible`
   - `LLM_MODEL`: e.g. `gemini-2.0-flash` or `llama-3.3-70b-versatile`
   - Provider API key matching `LLM_PROVIDER`: `GEMINI_API_KEY`, `GROQ_API_KEY`, or `OPENROUTER_API_KEY` (or `LOCAL_LLM_BASE_URL` + `LOCAL_LLM_API_KEY`).
5. **Function Configuration (`web/vercel.json`):** Both `/api/chat` and `/api/consolidate` run on the `nodejs` runtime with `maxDuration: 30`, stateless request validation, a `100 KB` body limit, `max_tokens` caps, and best-effort per-IP in-memory rate limiting (`10 req/min`, `100 req/day`). We also recommend configuring a hard monthly spend cap in your upstream LLM provider dashboard.
