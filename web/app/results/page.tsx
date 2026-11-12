import { ResultsView } from "@/components/ResultsView";
import { loadResultsSummaries } from "@/lib/results";

export default function ResultsPage() {
  const summaries = loadResultsSummaries();
  if (summaries.length === 0) {
    return <p>No results yet</p>;
  }
  return <ResultsView summaries={summaries} />;
}
