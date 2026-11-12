import Link from "next/link";

export default function HomePage() {
  return (
    <div className="space-y-8 max-w-4xl">
      <section className="space-y-3">
        <p className="font-mono text-xs uppercase tracking-wider text-sky-600 dark:text-sky-400">
          Research Project · Long-Term Memory for LLM Assistants
        </p>
        <h1 className="text-3xl sm:text-4xl font-bold tracking-tight">
          Does consolidated graph memory beat simpler baselines when user preferences change?
        </h1>
        <p className="text-base sm:text-lg text-slate-600 dark:text-slate-300 leading-relaxed">
          <strong>memory-lab</strong> tests four memory architectures behind a single{" "}
          <code className="font-mono text-sm">ingest_session / retrieve(query)</code> interface
          using an LLM-simulated user whose preferences, routines, and social aliases evolve across
          a multi-session ground-truth timeline. We report what the harness produces—including when
          simpler baselines win.
        </p>
        <div className="flex flex-wrap gap-3 pt-2">
          <Link
            href="/results"
            className="rounded-md bg-slate-900 dark:bg-slate-100 px-4 py-2 text-sm font-medium text-white dark:text-slate-900 hover:opacity-90"
          >
            View Evaluation Results
          </Link>
          <Link
            href="/demo"
            className="rounded-md border border-slate-300 dark:border-slate-700 px-4 py-2 text-sm font-medium hover:bg-slate-100 dark:hover:bg-slate-900"
          >
            Try Interactive Memory Inspector
          </Link>
          <Link
            href="/method"
            className="rounded-md border border-slate-300 dark:border-slate-700 px-4 py-2 text-sm font-medium hover:bg-slate-100 dark:hover:bg-slate-900"
          >
            Method & Limitations
          </Link>
        </div>
      </section>

      <section aria-labelledby="systems-heading" className="space-y-4">
        <h2 id="systems-heading" className="text-xl font-semibold">
          Four Memory Systems Under Comparison
        </h2>
        <div className="grid gap-4 sm:grid-cols-2">
          <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-4 space-y-1">
            <h3 className="font-mono text-sm font-semibold">1. none</h3>
            <p className="text-sm text-slate-600 dark:text-slate-400">
              No past session memory. Measures the floor of question answering from the query alone.
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-4 space-y-1">
            <h3 className="font-mono text-sm font-semibold">2. full_history</h3>
            <p className="text-sm text-slate-600 dark:text-slate-400">
              Raw past conversation transcripts truncated to the shared token budget (newest
              sessions retained first, rendered chronologically).
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-4 space-y-1">
            <h3 className="font-mono text-sm font-semibold">3. episodic_rag</h3>
            <p className="text-sm text-slate-600 dark:text-slate-400">
              Sessions chunked into timestamped turn windows and retrieved via Okapi BM25 + dense
              embeddings fused with Reciprocal Rank Fusion (RRF, k=60).
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-4 space-y-1">
            <h3 className="font-mono text-sm font-semibold">4. consolidated_graph</h3>
            <p className="text-sm text-slate-600 dark:text-slate-400">
              Extracts entities, alias links, and structured facts after each session into a small
              NetworkX graph. Resolves aliases into a single node and marks contradicted single-value
              facts as <code className="font-mono text-xs">superseded</code> with validity
              timestamps.
            </p>
          </div>
        </div>
      </section>

      <section aria-labelledby="probes-heading" className="space-y-4">
        <h2 id="probes-heading" className="text-xl font-semibold">
          Four Probe Categories
        </h2>
        <ul className="grid gap-3 sm:grid-cols-2 text-sm text-slate-700 dark:text-slate-300">
          <li className="rounded-lg border border-slate-200 dark:border-slate-800 p-3">
            <strong>Current preference:</strong> recalls a planted preference or attribute that
            remained stable across the timeline.
          </li>
          <li className="rounded-lg border border-slate-200 dark:border-slate-800 p-3">
            <strong>Changed preference:</strong> directly asks about a preference that changed
            mid-timeline (must report the new value).
          </li>
          <li className="rounded-lg border border-slate-200 dark:border-slate-800 p-3">
            <strong>Stale-fact avoidance:</strong> task-oriented prompt where applying the outdated
            preference is an error.
          </li>
          <li className="rounded-lg border border-slate-200 dark:border-slate-800 p-3">
            <strong>Alias resolution:</strong> asks about a person using an alias (e.g.{" "}
            <em>&ldquo;Priya&rdquo;</em>) when the fact was originally stated under a different
            bridged alias (e.g. <em>&ldquo;my sister&rdquo;</em>).
          </li>
        </ul>
      </section>
    </div>
  );
}
