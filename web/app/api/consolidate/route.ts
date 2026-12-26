import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { applyExtraction, ExtractionSchema } from "@/lib/graph";
import { LIMITS } from "@/lib/limits";
import {
  callLLM,
  ChatTurn,
  LLMNotConfiguredError,
  parseJsonLoose,
} from "@/lib/llm";
import { checkRateLimit, extractClientIp } from "@/lib/rateLimit";
import { MemoryStateSchema } from "@/lib/schemas";

export const runtime = "nodejs";
export const maxDuration = 30;

const ConsolidateRequestSchema = z.object({
  memory: MemoryStateSchema,
});

const EXTRACT_SYSTEM = `You consolidate a single conversation session into entity-graph updates.
Output ONLY a JSON object with this exact shape:
{
  "entities": [
    {"ref": "e1", "name": "Priya", "type": "person", "aliases": ["Priya", "my sister"], "matches_existing": "n1" | null}
  ],
  "alias_links": [
    {"alias": "my sister", "same_as": "Priya"}
  ],
  "facts": [
    {"subject": "user" | "e1" | "my sister", "predicate": "prefers_meeting_time", "object": "afternoon", "negated": false}
  ]
}

Allowed predicates (use these exact names whenever applicable):
- user preferences/routines: prefers_meeting_time, follows_diet, prefers_drink, main_exercise, commute_mode, work_music, prefers_vacation, prefers_contact
- person attributes: favorite_cuisine, lives_in, works_as, main_hobby, allergic_to
- general: likes, dislikes

Rules:
- Extract only facts stated or confirmed by the USER.
- When the user says a preference or fact has changed, emit ONLY the new current value with negated=false (the graph store automatically marks the old fact as superseded).
- When two aliases refer to the same person (e.g. "my sister Priya"), include an entry in alias_links.
- Set matches_existing only when it is the same person, including under a nickname. Sharing a role is not enough: two coworkers with different names are two separate entities.
- For a predicate outside the allowed list, earlier values are kept. If the user says a new value replaces an old one, also emit the old value with negated=true.`;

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

  const parsed = ConsolidateRequestSchema.safeParse(jsonBody);
  if (!parsed.success) {
    return NextResponse.json(
      { error: parsed.error.issues[0]?.message ?? "Invalid memory state." },
      { status: 400 }
    );
  }

  const { memory } = parsed.data;
  if (memory.currentSession.messages.length === 0) {
    return NextResponse.json(
      { error: "Current session has no messages to consolidate." },
      { status: 400 }
    );
  }

  const existingSummary =
    memory.graph.entities
      .filter((e) => e.id !== "n0")
      .map(
        (e) =>
          `- ${e.id}: canonical=${JSON.stringify(e.canonical)}, aliases=${JSON.stringify(e.aliases)}`
      )
      .join("\n") || "None yet.";

  const transcript = memory.currentSession.messages
    .map((m) => `${m.role.toUpperCase()}: ${m.content}`)
    .join("\n");

  const messages: ChatTurn[] = [
    { role: "system", content: EXTRACT_SYSTEM },
    {
      role: "user",
      content: `Session ID: ${memory.currentSession.id}\nExisting entities:\n${existingSummary}\n\nTranscript:\n${transcript}`,
    },
  ];

  let rawOutput: string;
  try {
    rawOutput = await callLLM(messages, {
      maxTokens: LIMITS.CONSOLIDATE_MAX_TOKENS,
      temperature: 0.0,
      jsonMode: true,
    });
  } catch (err) {
    if (err instanceof LLMNotConfiguredError) {
      return NextResponse.json({ error: err.message }, { status: 503 });
    }
    const msg = err instanceof Error ? err.message : "Upstream LLM call failed.";
    return NextResponse.json({ error: msg }, { status: 502 });
  }

  let extraction = ExtractionSchema.parse({});
  try {
    const parsedJson = parseJsonLoose(rawOutput);
    const validated = ExtractionSchema.safeParse(parsedJson);
    if (validated.success) {
      extraction = validated.data;
    }
  } catch {
    // keep empty extraction if model returned malformed JSON
  }

  const now = new Date().toISOString();
  const updated = structuredClone(memory);
  const ops = applyExtraction(
    updated.graph,
    extraction,
    updated.currentSession.id,
    now
  );

  // Chunk the finished session into turn windows of 4 messages and append to episodes (capped)
  const msgs = updated.currentSession.messages;
  const windowSize = 4;
  for (let i = 0; i < msgs.length; i += windowSize) {
    const slice = msgs.slice(i, i + windowSize);
    const header = `[${updated.currentSession.id} | ${now.slice(0, 10)}]`;
    const body = slice
      .map((m) => `${m.role === "user" ? "User" : "Assistant"}: ${m.content}`)
      .join("\n");
    updated.episodes.push({
      id: `ep_${updated.episodes.length + 1}`,
      sessionId: updated.currentSession.id,
      startedAt: now,
      text: `${header}\n${body}`.slice(0, 4000),
    });
  }
  if (updated.episodes.length > LIMITS.MAX_EPISODES) {
    updated.episodes = updated.episodes.slice(-LIMITS.MAX_EPISODES);
  }

  const nextSessNum =
    Number(updated.currentSession.id.replace(/\D+/g, "") || "1") + 1;
  updated.currentSession = {
    id: `sess_${nextSessNum}`,
    startedAt: now,
    messages: [],
  };

  return NextResponse.json({
    memory: updated,
    ops,
  });
}
