"use client";

import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ErrorBar,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { PROBE_LABELS, SYSTEM_LABELS } from "@/lib/results";
import { ResultsSummary } from "@/lib/schemas";

const SYSTEM_COLORS: Record<string, string> = {
  none: "#64748b",
  full_history: "#0284c7",
  episodic_rag: "#d97706",
  consolidated_graph: "#059669",
};

interface Props {
  summaries: ResultsSummary[];
}

export function ResultsView({ summaries }: Props) {
  const [selectedIdx, setSelectedIdx] = useState(0);
  const summary = summaries[selectedIdx] ?? summaries[0];
  if (!summary) {
    return <p>No results yet</p>;
  }

  const probeBuckets = [...summary.probe_types, "all"];
  const chartData = probeBuckets.map((pt) => {
    const row: Record<string, string | number | [number, number]> = {
      probe_type: PROBE_LABELS[pt] ?? pt,
    };
    for (const sys of summary.systems) {
      const m = summary.metrics.find(
        (item) => item.system === sys && item.probe_type === pt
      );
      const meanPct = m ? Number((m.mean * 100).toFixed(2)) : 0;
      const stdPct = m ? Number((m.std * 100).toFixed(2)) : 0;
      row[sys] = meanPct;
      row[`${sys}_err`] = [
        Math.min(meanPct, stdPct),
        Math.min(100 - meanPct, stdPct),
      ];
    }
    return row;
  });

  // Identify top-performing system overall so we report negative or positive findings plainly
  const overallRows = summary.metrics
    .filter((m) => m.probe_type === "all")
    .sort((a, b) => b.mean - a.mean);
  const topOverall = overallRows[0];
  const graphOverall = overallRows.find((m) => m.system === "consolidated_graph");

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">
            Evaluation Results: <span className="font-mono">{summary.experiment}</span>
          </h1>
          <p className="text-sm text-slate-600 dark:text-slate-400 mt-1">
            Seeds: <span className="font-mono">[{summary.seeds.join(", ")}]</span> ·{" "}
            {summary.n_personas_per_seed} personas/seed · {summary.n_sessions} sessions/persona ·{" "}
            Memory budget: <span className="font-mono">{summary.memory_budget_tokens}</span> tokens
          </p>
        </div>

        {summaries.length > 1 && (
          <div className="flex items-center gap-2">
            <label htmlFor="experiment-select" className="text-xs font-medium">
              Experiment:
            </label>
            <select
              id="experiment-select"
              value={selectedIdx}
              onChange={(e) => setSelectedIdx(Number(e.target.value))}
              className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 px-2.5 py-1 text-sm"
            >
              {summaries.map((s, idx) => (
                <option key={s.experiment + idx} value={idx}>
                  {s.experiment} ({s.created_at.slice(0, 10)})
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      {topOverall && graphOverall && (
        <section
          aria-label="Plain summary of findings"
          className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-900/60 p-4 text-sm"
        >
          <p className="font-medium text-slate-900 dark:text-slate-100">
            Overall finding:{" "}
            {topOverall.system === "consolidated_graph" ? (
              <>
                <code className="font-mono">consolidated_graph</code> achieved the highest overall
                mean accuracy ({(topOverall.mean * 100).toFixed(1)}% ±{" "}
                {(topOverall.std * 100).toFixed(1)}%).
              </>
            ) : (
              <>
                <code className="font-mono">{topOverall.system}</code> beat{" "}
                <code className="font-mono">consolidated_graph</code> overall (
                {(topOverall.mean * 100).toFixed(1)}% ± {(topOverall.std * 100).toFixed(1)}% vs.{" "}
                {(graphOverall.mean * 100).toFixed(1)}% ± {(graphOverall.std * 100).toFixed(1)}%).
              </>
            )}
          </p>
        </section>
      )}

      <section aria-labelledby="chart-heading" className="space-y-3">
        <div className="flex items-baseline justify-between flex-wrap gap-2">
          <h2 id="chart-heading" className="text-lg font-semibold">
            Accuracy by System and Probe Type (% ± 1 SD across seeds)
          </h2>
          <span className="text-xs text-slate-500">
            Error bars show ±1 sample standard deviation (ddof=1) across seeds (n={summary.seeds.length})
          </span>
        </div>

        <div className="h-96 w-full rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 16, right: 24, left: 8, bottom: 16 }}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
              <XAxis dataKey="probe_type" tick={{ fontSize: 12 }} />
              <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 12 }} />
              <Tooltip
                formatter={(value: number, name: string) => [
                  `${Number(value).toFixed(1)}%`,
                  SYSTEM_LABELS[name] ?? name,
                ]}
              />
              <Legend formatter={(value: string) => SYSTEM_LABELS[value] ?? value} />
              {summary.systems.map((sys) => (
                <Bar
                  key={sys}
                  dataKey={sys}
                  fill={SYSTEM_COLORS[sys] ?? "#6366f1"}
                  radius={[3, 3, 0, 0]}
                >
                  <ErrorBar
                    dataKey={`${sys}_err`}
                    width={4}
                    strokeWidth={1.5}
                    stroke="#0f172a"
                  />
                </Bar>
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section aria-labelledby="metrics-table-heading" className="space-y-3">
        <h2 id="metrics-table-heading" className="text-lg font-semibold">
          Exact Accuracy Table
        </h2>
        <div className="overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-800">
          <table className="w-full text-left text-xs sm:text-sm">
            <thead className="bg-slate-100 dark:bg-slate-900 text-slate-700 dark:text-slate-300">
              <tr>
                <th className="px-3 py-2 font-semibold">Probe Type</th>
                <th className="px-3 py-2 font-semibold">System</th>
                <th className="px-3 py-2 font-semibold text-right">Mean (%)</th>
                <th className="px-3 py-2 font-semibold text-right">Std (%)</th>
                <th className="px-3 py-2 font-semibold text-right">Per-Seed (%)</th>
                <th className="px-3 py-2 font-semibold text-right">N Probes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {summary.metrics.map((m) => (
                <tr key={`${m.probe_type}-${m.system}`}>
                  <td className="px-3 py-2">{PROBE_LABELS[m.probe_type] ?? m.probe_type}</td>
                  <td className="px-3 py-2 font-mono">{m.system}</td>
                  <td className="px-3 py-2 text-right font-mono">
                    {(m.mean * 100).toFixed(2)}
                  </td>
                  <td className="px-3 py-2 text-right font-mono">
                    {(m.std * 100).toFixed(2)}
                  </td>
                  <td className="px-3 py-2 text-right font-mono text-slate-500">
                    [{m.per_seed.map((v) => (v * 100).toFixed(1)).join(", ")}]
                  </td>
                  <td className="px-3 py-2 text-right font-mono">{m.n_probes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section aria-labelledby="sig-table-heading" className="space-y-3">
        <h2 id="sig-table-heading" className="text-lg font-semibold">
          Paired Wilcoxon Signed-Rank Tests (Pratt zero handling, Holm step-down adjusted)
        </h2>
        <div className="overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-800">
          <table className="w-full text-left text-xs sm:text-sm">
            <thead className="bg-slate-100 dark:bg-slate-900 text-slate-700 dark:text-slate-300">
              <tr>
                <th className="px-3 py-2 font-semibold">Probe Type</th>
                <th className="px-3 py-2 font-semibold">Comparison (B − A)</th>
                <th className="px-3 py-2 font-semibold text-right">N Pairs</th>
                <th className="px-3 py-2 font-semibold text-right">Mean Diff (pp)</th>
                <th className="px-3 py-2 font-semibold text-right">W Stat</th>
                <th className="px-3 py-2 font-semibold text-right">p (raw)</th>
                <th className="px-3 py-2 font-semibold text-right">p (Holm)</th>
                <th className="px-3 py-2 font-semibold text-right">Rank-Biserial r</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {summary.significance.map((s, i) => (
                <tr key={i}>
                  <td className="px-3 py-2">{PROBE_LABELS[s.probe_type] ?? s.probe_type}</td>
                  <td className="px-3 py-2 font-mono">
                    {s.system_b} vs {s.system_a}
                  </td>
                  <td className="px-3 py-2 text-right font-mono">
                    {s.n_pairs}
                    {s.underpowered ? " (underpowered)" : ""}
                  </td>
                  <td className="px-3 py-2 text-right font-mono">
                    {(s.mean_diff * 100).toFixed(2)}
                  </td>
                  <td className="px-3 py-2 text-right font-mono">{s.statistic.toFixed(2)}</td>
                  <td className="px-3 py-2 text-right font-mono">{s.p_value.toFixed(4)}</td>
                  <td className="px-3 py-2 text-right font-mono">{s.p_holm.toFixed(4)}</td>
                  <td className="px-3 py-2 text-right font-mono">{s.rank_biserial.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section
        aria-labelledby="meta-heading"
        className="grid gap-4 sm:grid-cols-2 rounded-lg border border-slate-200 dark:border-slate-800 p-4 text-xs sm:text-sm"
      >
        <div>
          <h3 id="meta-heading" className="font-semibold mb-2">
            Models & Provenance
          </h3>
          <dl className="space-y-1 text-slate-600 dark:text-slate-300">
            {Object.entries(summary.models).map(([role, model]) => (
              <div key={role} className="flex justify-between gap-2">
                <dt className="capitalize">{role}:</dt>
                <dd className="font-mono">{model}</dd>
              </div>
            ))}
            <div className="flex justify-between gap-2">
              <dt>Created:</dt>
              <dd className="font-mono">{summary.created_at}</dd>
            </div>
            {summary.git_commit && (
              <div className="flex justify-between gap-2">
                <dt>Git commit:</dt>
                <dd className="font-mono">{summary.git_commit}</dd>
              </div>
            )}
          </dl>
        </div>

        <div>
          <h3 className="font-semibold mb-2">Scoring & Judge Audit</h3>
          <dl className="space-y-1 text-slate-600 dark:text-slate-300">
            <div className="flex justify-between gap-2">
              <dt>Deterministic matcher share:</dt>
              <dd className="font-mono">
                {(summary.scoring.deterministic_share * 100).toFixed(1)}%
              </dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt>LLM judge fallback share:</dt>
              <dd className="font-mono">{(summary.scoring.judge_share * 100).toFixed(1)}%</dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt>Excluded probes (unrealized):</dt>
              <dd className="font-mono">{summary.excluded_probes?.count ?? 0}</dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt>Human–Judge agreement:</dt>
              <dd className="font-mono">
                {summary.scoring.judge_agreement
                  ? `${(summary.scoring.judge_agreement.percent_agreement * 100).toFixed(1)}% (κ=${summary.scoring.judge_agreement.cohens_kappa.toFixed(3)}, n=${summary.scoring.judge_agreement.n})`
                  : "Pending manual labeling of judge_sample_50.csv"}
              </dd>
            </div>
          </dl>
        </div>
      </section>
    </div>
  );
}
