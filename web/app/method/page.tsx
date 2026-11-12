import { loadResultsSummaries } from "@/lib/results";

export default function MethodPage() {
  const summaries = loadResultsSummaries();
  const mainAgreement = summaries[0]?.scoring.judge_agreement ?? null;

  return (
    <div className="space-y-8 max-w-4xl">
      <section className="space-y-3">
        <h1 className="text-2xl sm:text-3xl font-bold tracking-tight">
          Evaluation Method & Limitations
        </h1>
        <p className="text-sm sm:text-base text-slate-600 dark:text-slate-300 leading-relaxed">
          The evaluation harness in <code className="font-mono">/research</code> is designed to isolate
          how each memory representation handles temporal updates and entity aliases under an identical
          memory token budget and answerer prompt.
        </p>
      </section>

      <section aria-labelledby="pipeline-heading" className="space-y-4">
        <h2 id="pipeline-heading" className="text-xl font-semibold">
          How the Harness Works
        </h2>
        <ol className="list-decimal list-inside space-y-3 text-sm sm:text-base text-slate-700 dark:text-slate-300">
          <li>
            <strong>Seeded Ground-Truth Persona & Timeline:</strong> From an integer seed alone (no
            LLM), the simulator samples a user profile, a social circle with multiple aliases per
            person (e.g., <em>&ldquo;my sister&rdquo;</em>, <em>&ldquo;Priya&rdquo;</em>,{" "}
            <em>&ldquo;Pri&rdquo;</em>, plus pronouns), and attribute chains. A configurable fraction
            of attributes change once or twice across the 30-session timeline, with explicit{" "}
            <code className="font-mono text-xs">alias_bridge</code> events scheduled before alias
            probes.
          </li>
          <li>
            <strong>Session Realization & Leak Verification:</strong> For each session <em>k</em>,
            the simulator LLM receives only the events scheduled for session <em>k</em> (never
            future events) and writes the dialogue. A deterministic verifier checks that every
            planted surface form and alias appears in user turns and that no unscripted aliases
            leaked. Failed sessions are retried up to 3 times; any still-unrealized facts have
            their dependent probes excluded and counted in{" "}
            <code className="font-mono text-xs">excluded_probes</code>.
          </li>
          <li>
            <strong>Controlled Memory Budget:</strong> All four systems (<code className="font-mono text-xs">none</code>,{" "}
            <code className="font-mono text-xs">full_history</code>,{" "}
            <code className="font-mono text-xs">episodic_rag</code>,{" "}
            <code className="font-mono text-xs">consolidated_graph</code>) ingest the exact same
            sessions and retrieve a <code className="font-mono text-xs">MemoryContext</code> capped
            at the same token budget. The answerer prompt is identical across systems. Note that the
            interactive <code className="font-mono text-xs">/demo</code> page uses dependency-free
            BM25 retrieval in TypeScript for episode search, whereas the{" "}
            <code className="font-mono text-xs">/research</code> harness evaluates hybrid BM25 +
            dense embeddings fused by Reciprocal Rank Fusion.
          </li>
          <li>
            <strong>Deterministic Matching Before LLM Judge:</strong> Each answer is first checked
            against the ground-truth acceptable and rejected surface forms. The LLM judge is called{" "}
            <em>only</em> when deterministic matching returns{" "}
            <code className="font-mono text-xs">UNDECIDED</code>. Every judge decision is saved to{" "}
            <code className="font-mono text-xs">judge_decisions.jsonl</code>, and 50 randomly
            sampled judgments are exported to{" "}
            <code className="font-mono text-xs">judge_sample_50.csv</code> for manual human
            labeling.
          </li>
          <li>
            <strong>Paired Non-Parametric Statistics:</strong> Accuracy is aggregated per seed
            (mean and sample standard deviation, <code className="font-mono text-xs">ddof=1</code>),
            and systems are compared with two-sided paired Wilcoxon signed-rank tests (
            <code className="font-mono text-xs">zero_method=&quot;pratt&quot;</code>) across{" "}
            <code className="font-mono text-xs">(seed × persona)</code> units with Holm step-down
            multiple-testing correction.
          </li>
        </ol>
      </section>

      <section
        aria-labelledby="limitations-heading"
        className="rounded-lg border border-amber-300 dark:border-amber-800 bg-amber-50/60 dark:bg-amber-950/30 p-5 space-y-3"
      >
        <h2 id="limitations-heading" className="text-xl font-semibold text-amber-950 dark:text-amber-200">
          Limitations & Threats to Validity
        </h2>
        <ul className="list-disc list-inside space-y-2 text-sm sm:text-base text-slate-800 dark:text-slate-200">
          <li>
            <strong>A simulated user is not a user study:</strong> LLM-generated sessions follow a
            scripted timeline over a finite slot catalog. Real users express preferences implicitly,
            revisit topics unpredictably, and exhibit ambiguity that scripted personas do not
            capture.
          </li>
          <li>
            <strong>LLM-as-a-judge biases:</strong> Although deterministic surface-form matching
            handles the majority of evaluations, answers routed to the LLM judge are subject to
            verbosity, style, and self-preference biases.{" "}
            {mainAgreement ? (
              <span>
                On the hand-labeled audit sample (n={mainAgreement.n}), human–judge agreement is{" "}
                <strong>{(mainAgreement.percent_agreement * 100).toFixed(1)}%</strong> (Cohen&apos;s{" "}
                <span className="font-mono">κ = {mainAgreement.cohens_kappa.toFixed(3)}</span>,
                labeled {mainAgreement.labelled_at.slice(0, 10)}).
              </span>
            ) : (
              <span>
                The manual human–judge agreement number (percent agreement and Cohen&apos;s κ on the
                50-judgment sample in <code className="font-mono text-xs">judge_sample_50.csv</code>)
                will be reported here and in <code className="font-mono text-xs">/results</code> once
                the hand-labeled sample is scored via <code className="font-mono text-xs">memlab agreement</code>.
              </span>
            )}
          </li>
          <li>
            <strong>Small persona sets and statistical power:</strong> Results are computed over
            small persona and seed counts to keep API costs bounded. Paired Wilcoxon signed-rank
            tests require at least 6 non-zero paired differences to reach two-sided{" "}
            <span className="font-mono">p &lt; 0.05</span>; comparisons with fewer pairs are
            explicitly flagged as underpowered.
          </li>
          <li>
            <strong>Shared author bias in predicate schema:</strong> The graph extractor uses a
            generic predicate vocabulary (<code className="font-mono text-xs">prefers_meeting_time</code>,{" "}
            <code className="font-mono text-xs">favorite_cuisine</code>, etc.) that was authored
            alongside the simulator catalog. Open-domain conversations with unseen predicates may
            experience higher extraction loss or predicate fragmentation in{" "}
            <code className="font-mono text-xs">consolidated_graph</code>.
          </li>
        </ul>
      </section>
    </div>
  );
}
