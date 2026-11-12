"use client";

import { FormEvent, useEffect, useState } from "react";
import { ConsolidationOpsSummary } from "@/lib/graph";
import { LIMITS } from "@/lib/limits";
import { MemoryState } from "@/lib/schemas";
import {
  createEmptyMemoryState,
  createSampleMemoryState,
  loadMemoryFromStorage,
  saveMemoryToStorage,
} from "@/lib/storage";

interface RetrievalTrace {
  retrieval: string;
  query: string;
  episodes: Array<{
    id: string;
    sessionId: string;
    startedAt: string;
    score: number;
    snippet: string;
  }>;
  graphFacts: string[];
}

type InspectorTab = "trace" | "graph" | "superseded" | "episodes";

export function DemoWorkspace() {
  const [memory, setMemory] = useState<MemoryState | null>(null);
  const [input, setInput] = useState("");
  const [loadingChat, setLoadingChat] = useState(false);
  const [loadingConsolidate, setLoadingConsolidate] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastTrace, setLastTrace] = useState<RetrievalTrace | null>(null);
  const [lastOps, setLastOps] = useState<ConsolidationOpsSummary | null>(null);
  const [activeTab, setActiveTab] = useState<InspectorTab>("graph");

  useEffect(() => {
    setMemory(loadMemoryFromStorage());
  }, []);

  function updateMemory(next: MemoryState) {
    setMemory(next);
    saveMemoryToStorage(next);
  }

  async function handleSend(e: FormEvent) {
    e.preventDefault();
    if (!memory || !input.trim() || loadingChat || loadingConsolidate) return;
    setError(null);
    setLoadingChat(true);

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ memory, message: input.trim() }),
      });
      const data = await res.json();
      if (!res.ok) {
        setError(data.error || `Request failed (${res.status})`);
      } else {
        updateMemory(data.memory);
        setLastTrace(data.trace);
        setActiveTab("trace");
        setInput("");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Network error");
    } finally {
      setLoadingChat(false);
    }
  }

  async function handleConsolidate() {
    if (
      !memory ||
      memory.currentSession.messages.length === 0 ||
      loadingChat ||
      loadingConsolidate
    ) {
      return;
    }
    setError(null);
    setLoadingConsolidate(true);

    try {
      const res = await fetch("/api/consolidate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ memory }),
      });
      const data = await res.json();
      if (!res.ok) {
        setError(data.error || `Consolidation failed (${res.status})`);
      } else {
        updateMemory(data.memory);
        setLastOps(data.ops);
        setActiveTab("graph");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Network error");
    } finally {
      setLoadingConsolidate(false);
    }
  }

  if (!memory) {
    return (
      <p className="text-sm text-slate-500">Loading browser memory state…</p>
    );
  }

  const currentFacts = memory.graph.facts.filter((f) => f.status === "current");
  const supersededFacts = memory.graph.facts.filter(
    (f) => f.status !== "current"
  );
  const entityMap = new Map(memory.graph.entities.map((e) => [e.id, e]));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-4">
        <div className="space-y-1 max-w-3xl">
          <h1 className="text-2xl font-bold tracking-tight">
            Interactive Memory Inspector
          </h1>
          <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-400">
            All memory state (<code className="font-mono">episodes</code> +{" "}
            <code className="font-mono">graph</code>) lives in your browser&apos;s{" "}
            <code className="font-mono">localStorage</code> and is sent with each stateless request.{" "}
            <strong>Note:</strong> This web demo uses dependency-free{" "}
            <strong>BM25 retrieval</strong> in TypeScript for episode search, whereas the{" "}
            <code className="font-mono">/research</code> harness evaluates hybrid BM25 + dense
            embeddings fused by Reciprocal Rank Fusion.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => {
              const sample = createSampleMemoryState();
              updateMemory(sample);
              setLastTrace(null);
              setLastOps(null);
              setError(null);
            }}
            className="rounded border border-slate-300 dark:border-slate-700 px-2.5 py-1.5 text-xs font-medium hover:bg-slate-100 dark:hover:bg-slate-800"
          >
            Load Sample Memory
          </button>
          <button
            type="button"
            onClick={() => {
              const empty = createEmptyMemoryState();
              updateMemory(empty);
              setLastTrace(null);
              setLastOps(null);
              setError(null);
            }}
            className="rounded border border-slate-300 dark:border-slate-700 px-2.5 py-1.5 text-xs font-medium hover:bg-slate-100 dark:hover:bg-slate-800"
          >
            Reset Empty
          </button>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-lg border border-rose-300 dark:border-rose-800 bg-rose-50 dark:bg-rose-950/40 p-3 text-xs sm:text-sm text-rose-900 dark:text-rose-200"
        >
          {error}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left column: Chat session */}
        <section
          aria-label="Conversation session"
          className="lg:col-span-6 flex flex-col rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 overflow-hidden"
        >
          <div className="flex items-center justify-between border-b border-slate-200 dark:border-slate-800 px-4 py-3 bg-slate-50 dark:bg-slate-900/60">
            <div>
              <h2 className="text-sm font-semibold">
                Active Session:{" "}
                <span className="font-mono">{memory.currentSession.id}</span>
              </h2>
              <p className="text-xs text-slate-500">
                {memory.currentSession.messages.length} / {LIMITS.MAX_SESSION_MESSAGES} messages in
                current session
              </p>
            </div>
            <button
              type="button"
              onClick={handleConsolidate}
              disabled={
                memory.currentSession.messages.length === 0 ||
                loadingChat ||
                loadingConsolidate
              }
              className="rounded-md bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-500 disabled:opacity-40 disabled:cursor-not-allowed"
            >
              {loadingConsolidate ? "Consolidating…" : "End session"}
            </button>
          </div>

          <div className="flex-1 p-4 space-y-3 min-h-[20rem] max-h-[28rem] overflow-y-auto">
            {memory.currentSession.messages.length === 0 ? (
              <div className="text-xs sm:text-sm text-slate-500 space-y-2">
                <p>
                  No messages in <code className="font-mono">{memory.currentSession.id}</code> yet.
                  Try asking about facts in the preloaded sample graph or stating a preference
                  update:
                </p>
                <ul className="list-disc list-inside space-y-1 text-slate-600 dark:text-slate-400">
                  <li>
                    <em>&ldquo;What time of day do I prefer meetings?&rdquo;</em> (tests superseded
                    morning vs. current afternoon)
                  </li>
                  <li>
                    <em>&ldquo;What is Priya&apos;s favorite cuisine?&rdquo;</em> (tests alias
                    resolution between &ldquo;my sister&rdquo; and &ldquo;Priya&rdquo;)
                  </li>
                  <li>
                    <em>
                      &ldquo;Actually I switched my meeting preference to evenings now.&rdquo;
                    </em>{" "}
                    (then click <strong>End session</strong> to watch the graph supersede{" "}
                    <code className="font-mono">afternoon</code>)
                  </li>
                </ul>
              </div>
            ) : (
              memory.currentSession.messages.map((m, idx) => (
                <div
                  key={idx}
                  className={`flex ${
                    m.role === "user" ? "justify-end" : "justify-start"
                  }`}
                >
                  <div
                    className={`max-w-[85%] rounded-lg px-3 py-2 text-xs sm:text-sm ${
                      m.role === "user"
                        ? "bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900"
                        : "bg-slate-100 text-slate-900 dark:bg-slate-800 dark:text-slate-100"
                    }`}
                  >
                    <p className="whitespace-pre-wrap">{m.content}</p>
                  </div>
                </div>
              ))
            )}
          </div>

          <form
            onSubmit={handleSend}
            className="border-t border-slate-200 dark:border-slate-800 p-3 space-y-2"
          >
            <label htmlFor="chat-message-input" className="sr-only">
              Message
            </label>
            <div className="flex gap-2">
              <input
                id="chat-message-input"
                type="text"
                value={input}
                maxLength={LIMITS.MAX_MESSAGE_CHARS}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask a question or state a new/changed preference…"
                className="flex-1 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-sky-500"
              />
              <button
                type="submit"
                disabled={!input.trim() || loadingChat || loadingConsolidate}
                className="rounded-md bg-slate-900 dark:bg-slate-100 px-4 py-2 text-sm font-medium text-white dark:text-slate-900 hover:opacity-90 disabled:opacity-40"
              >
                {loadingChat ? "Sending…" : "Send"}
              </button>
            </div>
            <div className="flex justify-between text-[11px] text-slate-500">
              <span>
                Click &ldquo;End session&rdquo; after chatting to run 1 LLM consolidation call and
                update the graph.
              </span>
              <span className="font-mono">
                {input.length}/{LIMITS.MAX_MESSAGE_CHARS}
              </span>
            </div>
          </form>
        </section>

        {/* Right column: Memory Inspector */}
        <section
          aria-label="Memory inspector"
          className="lg:col-span-6 flex flex-col rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 overflow-hidden"
        >
          <div
            role="tablist"
            aria-label="Memory inspector views"
            className="flex border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-900/60 px-2 pt-2 gap-1 overflow-x-auto"
          >
            {(
              [
                {
                  id: "graph",
                  label: `Entity Graph (${memory.graph.entities.length} nodes, ${currentFacts.length} active)`,
                },
                {
                  id: "superseded",
                  label: `Superseded & Merges (${supersededFacts.length})`,
                },
                {
                  id: "trace",
                  label: "Last Retrieval Trace",
                },
                {
                  id: "episodes",
                  label: `Episodes (${memory.episodes.length})`,
                },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                role="tab"
                type="button"
                aria-selected={activeTab === tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`px-3 py-2 text-xs font-medium rounded-t-md border-b-2 transition-colors whitespace-nowrap ${
                  activeTab === tab.id
                    ? "border-sky-600 text-sky-600 dark:border-sky-400 dark:text-sky-400 bg-white dark:bg-slate-900"
                    : "border-transparent text-slate-600 dark:text-slate-400 hover:text-slate-900"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          <div className="p-4 flex-1 min-h-[24rem] max-h-[32rem] overflow-y-auto space-y-4 text-xs sm:text-sm">
            {lastOps && (
              <div className="rounded-md border border-emerald-300 dark:border-emerald-800 bg-emerald-50/70 dark:bg-emerald-950/30 p-3 space-y-1 text-xs">
                <p className="font-semibold text-emerald-950 dark:text-emerald-200">
                  Last Session Consolidation Updates:
                </p>
                <p>
                  New entities:{" "}
                  <span className="font-mono">
                    {lastOps.newEntities.length > 0
                      ? lastOps.newEntities.join(", ")
                      : "none"}
                  </span>
                </p>
                <p>
                  Alias merges:{" "}
                  <span className="font-mono">
                    {lastOps.aliasMerges.length > 0
                      ? lastOps.aliasMerges
                          .map((m) => `${m.from} → ${m.into}`)
                          .join(", ")
                      : "none"}
                  </span>
                </p>
                <p>
                  New facts:{" "}
                  <span className="font-mono">
                    {lastOps.newFacts.length > 0
                      ? lastOps.newFacts.join("; ")
                      : "none"}
                  </span>
                </p>
                <p>
                  Superseded facts:{" "}
                  <span className="font-mono">
                    {lastOps.superseded.length > 0
                      ? lastOps.superseded.join("; ")
                      : "none"}
                  </span>
                </p>
              </div>
            )}

            {activeTab === "graph" && (
              <div className="space-y-4">
                {memory.graph.entities.map((ent) => {
                  const entFacts = currentFacts.filter(
                    (f) => f.subject === ent.id
                  );
                  return (
                    <div
                      key={ent.id}
                      className="rounded-md border border-slate-200 dark:border-slate-800 p-3 space-y-2"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-xs px-1.5 py-0.5 rounded bg-slate-200 dark:bg-slate-800">
                            {ent.id}
                          </span>
                          <span className="font-semibold">{ent.canonical}</span>
                          <span className="text-xs text-slate-500">
                            ({ent.type})
                          </span>
                        </div>
                        <div className="flex flex-wrap gap-1">
                          {ent.aliases.map((al) => (
                            <span
                              key={al}
                              className="rounded-full bg-sky-100 dark:bg-sky-950 text-sky-800 dark:text-sky-300 px-2 py-0.5 text-[11px] font-mono"
                            >
                              {al}
                            </span>
                          ))}
                        </div>
                      </div>

                      {entFacts.length === 0 ? (
                        <p className="text-xs text-slate-500 italic">
                          No current active facts on this node.
                        </p>
                      ) : (
                        <ul className="space-y-1">
                          {entFacts.map((f) => (
                            <li
                              key={f.id}
                              className="flex items-center justify-between gap-2 rounded bg-slate-50 dark:bg-slate-800/50 px-2.5 py-1.5 font-mono text-xs"
                            >
                              <span>
                                <span className="text-emerald-600 dark:text-emerald-400 font-semibold">
                                  [CURRENT]
                                </span>{" "}
                                {f.predicate}: <strong>{f.object}</strong>
                              </span>
                              <span className="text-[11px] text-slate-500">
                                {f.id} · {f.valid_from.slice(0, 10)}
                              </span>
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>
                  );
                })}
              </div>
            )}

            {activeTab === "superseded" && (
              <div className="space-y-4">
                <div>
                  <h3 className="font-semibold mb-2">
                    Superseded & Retracted Facts ({supersededFacts.length})
                  </h3>
                  {supersededFacts.length === 0 ? (
                    <p className="text-xs text-slate-500">
                      No superseded facts yet.
                    </p>
                  ) : (
                    <ul className="space-y-2">
                      {supersededFacts.map((f) => {
                        const subj = entityMap.get(f.subject);
                        return (
                          <li
                            key={f.id}
                            className="rounded border border-amber-200 dark:border-amber-900/60 bg-amber-50/40 dark:bg-amber-950/20 p-2.5 font-mono text-xs space-y-1"
                          >
                            <div className="flex justify-between">
                              <span className="text-amber-700 dark:text-amber-400 font-semibold">
                                [{f.status.toUpperCase()} by{" "}
                                {f.superseded_by ?? "negation"}]
                              </span>
                              <span className="text-slate-500">{f.id}</span>
                            </div>
                            <div>
                              {subj?.canonical ?? f.subject} | {f.predicate}:{" "}
                              <span className="line-through">{f.object}</span>
                            </div>
                            <div className="text-[11px] text-slate-500">
                              valid {f.valid_from.slice(0, 10)} →{" "}
                              {f.valid_to ? f.valid_to.slice(0, 10) : "now"} (source:{" "}
                              {f.source_session})
                            </div>
                          </li>
                        );
                      })}
                    </ul>
                  )}
                </div>

                <div>
                  <h3 className="font-semibold mb-2">
                    Entity Alias Merges ({memory.graph.merges.length})
                  </h3>
                  {memory.graph.merges.length === 0 ? (
                    <p className="text-xs text-slate-500">
                      No entity merges recorded yet.
                    </p>
                  ) : (
                    <ul className="space-y-1 font-mono text-xs">
                      {memory.graph.merges.map((m, i) => (
                        <li
                          key={i}
                          className="rounded bg-slate-100 dark:bg-slate-800 px-2.5 py-1.5"
                        >
                          merged node <strong>{m.from}</strong> →{" "}
                          <strong>{m.into}</strong> ({m.reason} at{" "}
                          {m.at.slice(0, 10)})
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              </div>
            )}

            {activeTab === "trace" && (
              <div className="space-y-4">
                {!lastTrace ? (
                  <p className="text-xs text-slate-500">
                    Send a chat message to inspect the BM25 episode retrieval trace and graph facts
                    supplied to the assistant.
                  </p>
                ) : (
                  <>
                    <div>
                      <p className="text-xs text-slate-500">
                        Query:{" "}
                        <span className="font-mono text-slate-800 dark:text-slate-200">
                          {lastTrace.query}
                        </span>{" "}
                        · Retriever:{" "}
                        <span className="font-mono">{lastTrace.retrieval}</span>
                      </p>
                    </div>

                    <div>
                      <h3 className="font-semibold mb-1.5">
                        Graph Facts Injected ({lastTrace.graphFacts.length})
                      </h3>
                      {lastTrace.graphFacts.length === 0 ? (
                        <p className="text-xs text-slate-500">
                          No graph facts matched.
                        </p>
                      ) : (
                        <ul className="space-y-1 font-mono text-xs">
                          {lastTrace.graphFacts.map((line, i) => (
                            <li
                              key={i}
                              className="rounded bg-slate-100 dark:bg-slate-800 px-2.5 py-1.5"
                            >
                              {line}
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>

                    <div>
                      <h3 className="font-semibold mb-1.5">
                        BM25 Retrieved Episodes ({lastTrace.episodes.length})
                      </h3>
                      {lastTrace.episodes.length === 0 ? (
                        <p className="text-xs text-slate-500">
                          No episodes had positive BM25 overlap with the query.
                        </p>
                      ) : (
                        <ul className="space-y-2">
                          {lastTrace.episodes.map((ep) => (
                            <li
                              key={ep.id}
                              className="rounded border border-slate-200 dark:border-slate-800 p-2.5 space-y-1"
                            >
                              <div className="flex justify-between font-mono text-xs text-sky-700 dark:text-sky-400">
                                <span>
                                  {ep.id} ({ep.sessionId})
                                </span>
                                <span>BM25 score: {ep.score.toFixed(3)}</span>
                              </div>
                              <p className="whitespace-pre-wrap font-mono text-xs text-slate-700 dark:text-slate-300">
                                {ep.snippet}
                              </p>
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>
                  </>
                )}
              </div>
            )}

            {activeTab === "episodes" && (
              <div className="space-y-2">
                {memory.episodes.length === 0 ? (
                  <p className="text-xs text-slate-500">
                    No archived episodes yet. End a session to chunk and store it.
                  </p>
                ) : (
                  memory.episodes.map((ep) => (
                    <div
                      key={ep.id}
                      className="rounded border border-slate-200 dark:border-slate-800 p-2.5 space-y-1"
                    >
                      <div className="flex justify-between font-mono text-xs text-slate-500">
                        <span>
                          {ep.id} · {ep.sessionId}
                        </span>
                        <span>{ep.startedAt.slice(0, 10)}</span>
                      </div>
                      <p className="whitespace-pre-wrap font-mono text-xs">
                        {ep.text}
                      </p>
                    </div>
                  ))
                )}
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
