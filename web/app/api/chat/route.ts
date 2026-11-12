import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { bm25Rank } from "@/lib/bm25";
import { retrieveGraphFacts } from "@/lib/graph";
import { LIMITS } from "@/lib/limits";
import { callLLM, ChatTurn, LLMNotConfiguredError } from "@/lib/llm";
import { checkRateLimit, extractClientIp } from "@/lib/rateLimit";
import { MemoryStateSchema } from "@/lib/schemas";

export const runtime = "nodejs";
export const maxDuration = 30;

const ChatRequestSchema = z.object({
  memory: MemoryStateSchema,
  message: z
    .string()
    .trim()
    .min(1, "Message cannot be empty")
    .max(
      LIMITS.MAX_MESSAGE_CHARS,
      `Message exceeds ${LIMITS.MAX_MESSAGE_CHARS} characters`
    ),
});

const SYSTEM_PROMPT = `You are a helpful personal assistant in the memory-lab interactive demo.
You are given a <memory_context> containing:
1) Consolidated entity-graph facts (with [CURRENT] and [SUPERSEDED] labels and entity aliases), and
2) Past conversation episodes retrieved via BM25.

Rules:
- Base your answer on <memory_context> and the current conversation.
- When a fact was superseded by a newer value, always use the [CURRENT] value and never apply a [SUPERSEDED] value as current.
- Keep answers concise and direct.`;

export async function POST(req: NextRequest) {
  const contentLength = Number(req.headers.get("content-length") || "0");
  if (contentLength > LIMITS.MAX_REQUEST_BYTES) {
    return NextResponse.json(
      { error: `Request payload exceeds ${LIMITS.MAX_REQUEST_BYTES} bytes.` },
      { status: 413 }
    );
  }

  const rawBody = await req.text();
  if (Buffer.byteLength(rawBody, "utf8") > LIMITS.MAX_REQUEST_BYTES) {
    return NextResponse.json(
      { error: `Request payload exceeds ${LIMITS.MAX_REQUEST_BYTES} bytes.` },
      { status: 413 }
    );
  }

  const ip = extractClientIp(req.headers);
  const rl = checkRateLimit(ip);
  if (!rl.allowed) {
    return NextResponse.json(
      {
        error: `Rate limit exceeded. Try again in ${rl.retryAfterSeconds}s.`,
      },
      {
        status: 429,
        headers: { "Retry-After": String(rl.retryAfterSeconds) },
      }
    );
  }

  let jsonBody: unknown;
  try {
    jsonBody = JSON.parse(rawBody);
  } catch {
    return NextResponse.json({ error: "Invalid JSON body." }, { status: 400 });
  }

  const parsed = ChatRequestSchema.safeParse(jsonBody);
  if (!parsed.success) {
    return NextResponse.json(
      { error: parsed.error.issues[0]?.message ?? "Invalid request schema." },
      { status: 400 }
    );
  }

  const { memory, message } = parsed.data;
  if (memory.currentSession.messages.length >= LIMITS.MAX_SESSION_MESSAGES) {
    return NextResponse.json(
      {
        error: `Session limit (${LIMITS.MAX_SESSION_MESSAGES} messages) reached. Click "End session" to consolidate into the graph.`,
      },
      { status: 400 }
    );
  }

  // 1. BM25 retrieval over past episodes in TypeScript
  const docs = memory.episodes.map((ep) => ep.text);
  const hits = bm25Rank(docs, message, LIMITS.BM25_TOP_K);
  const retrievedEpisodes = hits.map((h) => {
    const ep = memory.episodes[h.index]!;
    return {
      id: ep.id,
      sessionId: ep.sessionId,
      startedAt: ep.startedAt,
      score: h.score,
      snippet: ep.text.slice(0, 320),
    };
  });

  // 2. Entity + recency retrieval from the consolidated graph
  const graphFacts = retrieveGraphFacts(
    memory.graph,
    message,
    LIMITS.GRAPH_MAX_FACTS_IN_PROMPT
  );

  const contextSections: string[] = [];
  if (graphFacts.length > 0) {
    contextSections.push(`Consolidated Graph Facts:\n${graphFacts.join("\n")}`);
  }
  if (retrievedEpisodes.length > 0) {
    contextSections.push(
      `BM25 Retrieved Episodes:\n${retrievedEpisodes
        .map((e) => `(${e.id}, score=${e.score.toFixed(2)}) ${e.snippet}`)
        .join("\n\n")}`
    );
  }
  const memoryBlock =
    contextSections.length > 0
      ? contextSections.join("\n\n")
      : "(no prior consolidated facts or matching episodes)";

  const turns: ChatTurn[] = [
    { role: "system", content: SYSTEM_PROMPT },
    {
      role: "system",
      content: `<memory_context>\n${memoryBlock}\n</memory_context>`,
    },
    ...memory.currentSession.messages.map((m) => ({
      role: m.role,
      content: m.content,
    })),
    { role: "user", content: message },
  ];

  let answer: string;
  try {
    answer = await callLLM(turns, {
      maxTokens: LIMITS.CHAT_MAX_TOKENS,
      temperature: 0.2,
    });
  } catch (err) {
    if (err instanceof LLMNotConfiguredError) {
      return NextResponse.json({ error: err.message }, { status: 503 });
    }
    const msg = err instanceof Error ? err.message : "Upstream LLM call failed.";
    return NextResponse.json({ error: msg }, { status: 502 });
  }

  const now = new Date().toISOString();
  const updatedMemory = structuredClone(memory);
  updatedMemory.currentSession.messages.push(
    { role: "user", content: message, timestamp: now },
    { role: "assistant", content: answer, timestamp: now }
  );

  return NextResponse.json({
    answer,
    trace: {
      retrieval: "bm25",
      query: message,
      episodes: retrievedEpisodes,
      graphFacts,
    },
    memory: updatedMemory,
  });
}
