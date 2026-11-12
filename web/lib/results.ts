import rawResults from "@/generated/results.json";
import { ResultsSummary, ResultsSummarySchema } from "@/lib/schemas";
import { z } from "zod";

export function loadResultsSummaries(): ResultsSummary[] {
  const parsed = z.array(ResultsSummarySchema).safeParse(rawResults);
  if (!parsed.success) {
    throw new Error(`Invalid generated/results.json schema: ${parsed.error.message}`);
  }
  return parsed.data;
}

export const SYSTEM_LABELS: Record<string, string> = {
  none: "none (no memory)",
  full_history: "full_history (raw context)",
  episodic_rag: "episodic_rag (BM25 + dense RRF)",
  consolidated_graph: "consolidated_graph (entity graph)",
};

export const PROBE_LABELS: Record<string, string> = {
  current_preference: "Current Preference",
  changed_preference: "Changed Preference",
  stale_fact_avoidance: "Stale-Fact Avoidance",
  alias_resolution: "Alias Resolution",
  all: "Overall (All Probes)",
};
