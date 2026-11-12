import { MemoryState, MemoryStateSchema } from "@/lib/schemas";

const STORAGE_KEY = "memlab_demo_memory_v1";

export function createEmptyMemoryState(): MemoryState {
  const now = new Date().toISOString();
  return {
    schema_version: 1,
    episodes: [],
    graph: {
      schema_version: 1,
      entities: [
        {
          id: "n0",
          type: "user",
          canonical: "user",
          aliases: ["user"],
          first_seen: now,
          last_seen: now,
        },
      ],
      facts: [],
      merges: [],
      redirects: {},
      counters: { entity: 0, fact: 0 },
    },
    currentSession: {
      id: "sess_1",
      startedAt: now,
      messages: [],
    },
  };
}

/**
 * Sample multi-session memory state illustrating alias merging ("my sister" <-> "Priya")
 * and fact supersession (morning -> afternoon meetings) so users can inspect the graph
 * immediately or reset to an empty state.
 */
export function createSampleMemoryState(): MemoryState {
  return {
    schema_version: 1,
    episodes: [
      {
        id: "ep_1",
        sessionId: "sess_1",
        startedAt: "2026-01-10T09:00:00Z",
        text: "[sess_1 | 2026-01-10]\nUser: I prefer morning meetings before noon, and my sister loves Thai food.\nAssistant: Got it—morning meetings for you and Thai cuisine for your sister.",
      },
      {
        id: "ep_2",
        sessionId: "sess_2",
        startedAt: "2026-01-18T14:30:00Z",
        text: "[sess_2 | 2026-01-18]\nUser: Quick update: my schedule flipped, so I now prefer afternoon meetings instead of mornings. Also, my sister Priya moved to Toronto.\nAssistant: Noted! I'll schedule your meetings in the afternoon and remember that Priya lives in Toronto.",
      },
    ],
    graph: {
      schema_version: 1,
      entities: [
        {
          id: "n0",
          type: "user",
          canonical: "user",
          aliases: ["user"],
          first_seen: "2026-01-10T09:00:00Z",
          last_seen: "2026-01-18T14:30:00Z",
        },
        {
          id: "n1",
          type: "person",
          canonical: "Priya",
          aliases: ["my sister", "Priya"],
          first_seen: "2026-01-10T09:00:00Z",
          last_seen: "2026-01-18T14:30:00Z",
        },
      ],
      facts: [
        {
          id: "x1",
          subject: "n0",
          predicate: "prefers_meeting_time",
          object: "morning",
          cardinality: "single",
          status: "superseded",
          valid_from: "2026-01-10T09:00:00Z",
          valid_to: "2026-01-18T14:30:00Z",
          superseded_by: "x3",
          source_session: "sess_1",
          last_confirmed: "2026-01-10T09:00:00Z",
        },
        {
          id: "x2",
          subject: "n1",
          predicate: "favorite_cuisine",
          object: "Thai",
          cardinality: "single",
          status: "current",
          valid_from: "2026-01-10T09:00:00Z",
          valid_to: null,
          superseded_by: null,
          source_session: "sess_1",
          last_confirmed: "2026-01-10T09:00:00Z",
        },
        {
          id: "x3",
          subject: "n0",
          predicate: "prefers_meeting_time",
          object: "afternoon",
          cardinality: "single",
          status: "current",
          valid_from: "2026-01-18T14:30:00Z",
          valid_to: null,
          superseded_by: null,
          source_session: "sess_2",
          last_confirmed: "2026-01-18T14:30:00Z",
        },
        {
          id: "x4",
          subject: "n1",
          predicate: "lives_in",
          object: "Toronto",
          cardinality: "single",
          status: "current",
          valid_from: "2026-01-18T14:30:00Z",
          valid_to: null,
          superseded_by: null,
          source_session: "sess_2",
          last_confirmed: "2026-01-18T14:30:00Z",
        },
      ],
      merges: [
        {
          from: "n2",
          into: "n1",
          at: "2026-01-18T14:30:00Z",
          reason: "alias_assertion",
        },
      ],
      redirects: { n2: "n1" },
      counters: { entity: 2, fact: 4 },
    },
    currentSession: {
      id: "sess_3",
      startedAt: new Date().toISOString(),
      messages: [],
    },
  };
}

export function loadMemoryFromStorage(): MemoryState {
  if (typeof window === "undefined") {
    return createSampleMemoryState();
  }
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return createSampleMemoryState();
    const parsed = MemoryStateSchema.safeParse(JSON.parse(raw));
    return parsed.success ? parsed.data : createSampleMemoryState();
  } catch {
    return createSampleMemoryState();
  }
}

export function saveMemoryToStorage(state: MemoryState): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch {
    // ignore quota errors
  }
}
