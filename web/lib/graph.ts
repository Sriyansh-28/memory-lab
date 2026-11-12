/**
 * Deterministic entity resolution, alias merging, and fact supersession in TypeScript.
 * Mirrors `research/src/memlab/memory/graph/{predicates,resolve,supersede,retrieve}.py`
 * and is verified against the shared fixtures in `../fixtures/graph_ops/*.json`.
 */

import { z } from "zod";
import { tokenize } from "@/lib/bm25";
import {
  EntityType,
  EntityTypeSchema,
  GraphEntity,
  GraphFact,
  GraphState,
} from "@/lib/schemas";

export const USER_NODE_ID = "n0";
const USER_ALIASES = new Set(["user", "i", "me", "myself"]);

const PREDICATE_CARDINALITY: Record<string, "single" | "multi"> = {
  prefers_meeting_time: "single",
  follows_diet: "single",
  prefers_drink: "single",
  main_exercise: "single",
  commute_mode: "single",
  work_music: "single",
  prefers_vacation: "single",
  prefers_contact: "single",
  favorite_cuisine: "single",
  lives_in: "single",
  works_as: "single",
  main_hobby: "single",
  allergic_to: "multi",
  likes: "multi",
  dislikes: "multi",
};

const PREDICATE_SYNONYMS: Record<string, string> = {
  meeting_time: "prefers_meeting_time",
  meeting_time_preference: "prefers_meeting_time",
  preferred_meeting_time: "prefers_meeting_time",
  diet: "follows_diet",
  dietary_preference: "follows_diet",
  drink: "prefers_drink",
  go_to_drink: "prefers_drink",
  favorite_drink: "prefers_drink",
  beverage: "prefers_drink",
  exercise: "main_exercise",
  workout: "main_exercise",
  fitness: "main_exercise",
  commute: "commute_mode",
  transport: "commute_mode",
  transportation: "commute_mode",
  music: "work_music",
  focus_music: "work_music",
  favorite_music: "work_music",
  vacation: "prefers_vacation",
  holiday: "prefers_vacation",
  contact: "prefers_contact",
  contact_method: "prefers_contact",
  communication_channel: "prefers_contact",
  cuisine: "favorite_cuisine",
  food: "favorite_cuisine",
  city: "lives_in",
  location: "lives_in",
  residence: "lives_in",
  job: "works_as",
  occupation: "works_as",
  profession: "works_as",
  role: "works_as",
  hobby: "main_hobby",
  pastime: "main_hobby",
  allergy: "allergic_to",
  food_allergy: "allergic_to",
};

export function canonicalPredicate(raw: string): string {
  const key = raw.trim().toLowerCase().replace(/[\s-]+/g, "_");
  return PREDICATE_SYNONYMS[key] ?? key;
}

export function cardinalityOf(predicate: string): "single" | "multi" {
  return PREDICATE_CARDINALITY[canonicalPredicate(predicate)] ?? "single";
}

function collapseWs(s: string): string {
  return s.trim().replace(/\s+/g, " ");
}

export function normalizeAlias(alias: string): string {
  let s = collapseWs(alias).toLowerCase();
  if (s.endsWith("'s") || s.endsWith("\u2019s")) {
    s = s.slice(0, -2).trim();
  }
  return s;
}

export function normalizeObject(value: string): string {
  return collapseWs(value).toLowerCase();
}

function entityNum(id: string): number {
  if (id.startsWith("n") && /^\d+$/.test(id.slice(1))) {
    return Number(id.slice(1));
  }
  return 1_000_000_000;
}

function factNum(id: string): number {
  if (id.startsWith("x") && /^\d+$/.test(id.slice(1))) {
    return Number(id.slice(1));
  }
  return 0;
}

function isRelational(name: string): boolean {
  return normalizeAlias(name).startsWith("my ");
}

export function ensureUserNode(state: GraphState, timestamp: string): GraphEntity {
  const existing = state.entities.find((e) => e.id === USER_NODE_ID);
  if (existing) {
    if (timestamp > existing.last_seen) {
      existing.last_seen = timestamp;
    }
    return existing;
  }
  const userEnt: GraphEntity = {
    id: USER_NODE_ID,
    type: "user",
    canonical: "user",
    aliases: ["user"],
    first_seen: timestamp,
    last_seen: timestamp,
  };
  state.entities.unshift(userEnt);
  return userEnt;
}

export function resolveRedirect(state: GraphState, entityId: string): string {
  const seen = new Set<string>();
  let cur = entityId;
  while (cur in state.redirects && !seen.has(cur)) {
    seen.add(cur);
    cur = state.redirects[cur]!;
  }
  return cur;
}

export function findEntityByAlias(state: GraphState, alias: string): GraphEntity | null {
  const norm = normalizeAlias(alias);
  if (!norm) return null;
  if (USER_ALIASES.has(norm)) {
    return state.entities.find((e) => e.id === USER_NODE_ID) ?? null;
  }
  const targetId = resolveRedirect(state, alias.trim());
  const byId = state.entities.find((e) => e.id === targetId);
  if (byId) return byId;

  for (const e of state.entities) {
    if (normalizeAlias(e.canonical) === norm) return e;
    for (const a of e.aliases) {
      if (normalizeAlias(a) === norm) return e;
    }
  }
  return null;
}

function addAliases(entity: GraphEntity, newAliases: string[]): void {
  const existing = new Set(entity.aliases.map((a) => normalizeAlias(a)));
  for (const raw of newAliases) {
    const cleaned = collapseWs(raw);
    const norm = normalizeAlias(cleaned);
    if (!norm || USER_ALIASES.has(norm) || existing.has(norm)) continue;
    entity.aliases.push(cleaned);
    existing.add(norm);
  }
}

export function mergeEntities(
  state: GraphState,
  idA: string,
  idB: string,
  timestamp: string,
  reason: string = "alias_assertion"
): GraphEntity {
  const targetA = resolveRedirect(state, idA);
  const targetB = resolveRedirect(state, idB);
  const entA = state.entities.find((e) => e.id === targetA);
  const entB = state.entities.find((e) => e.id === targetB);
  if (!entA || !entB) {
    throw new Error(`Cannot merge unknown entity ids: ${idA} -> ${targetA}, ${idB} -> ${targetB}`);
  }
  if (targetA === targetB) return entA;
  if (targetA === USER_NODE_ID || targetB === USER_NODE_ID) {
    return targetA !== USER_NODE_ID ? entA : entB;
  }

  const [keep, drop] =
    entityNum(targetA) <= entityNum(targetB) ? [entA, entB] : [entB, entA];

  if (isRelational(keep.canonical) && !isRelational(drop.canonical)) {
    keep.canonical = drop.canonical;
  }
  addAliases(keep, [drop.canonical, ...drop.aliases]);
  if (drop.first_seen < keep.first_seen) keep.first_seen = drop.first_seen;
  const maxSeen = [keep.last_seen, drop.last_seen, timestamp].sort().at(-1)!;
  keep.last_seen = maxSeen;

  state.entities = state.entities.filter((e) => e.id !== drop.id);
  for (const f of state.facts) {
    if (f.subject === drop.id) {
      f.subject = keep.id;
    }
  }
  state.redirects[drop.id] = keep.id;
  for (const [k, v] of Object.entries(state.redirects)) {
    if (v === drop.id) {
      state.redirects[k] = keep.id;
    }
  }
  state.merges.push({
    from: drop.id,
    into: keep.id,
    at: timestamp,
    reason,
  });
  return keep;
}

export function upsertEntity(
  state: GraphState,
  name: string,
  entityType: EntityType,
  aliases: string[],
  timestamp: string,
  matchesExisting?: string | null
): GraphEntity {
  ensureUserNode(state, timestamp);
  const candidates = [matchesExisting, name, ...aliases].filter(
    (c): c is string => Boolean(c && c.trim())
  );
  if (candidates.some((c) => USER_ALIASES.has(normalizeAlias(c)))) {
    return ensureUserNode(state, timestamp);
  }

  const matchedNodes: GraphEntity[] = [];
  const seenIds = new Set<string>();
  for (const cand of candidates) {
    const found = findEntityByAlias(state, cand);
    if (found && found.id !== USER_NODE_ID && !seenIds.has(found.id)) {
      matchedNodes.push(found);
      seenIds.add(found.id);
    }
  }

  if (matchedNodes.length === 0) {
    state.counters.entity += 1;
    const entId = `n${state.counters.entity}`;
    const canonical = collapseWs(name) || entId;
    const ent: GraphEntity = {
      id: entId,
      type: entityType === "user" ? "person" : entityType,
      canonical,
      aliases: [],
      first_seen: timestamp,
      last_seen: timestamp,
    };
    addAliases(ent, [canonical, ...aliases]);
    state.entities.push(ent);
    return ent;
  }

  let primary = matchedNodes[0]!;
  for (const other of matchedNodes.slice(1)) {
    primary = mergeEntities(state, primary.id, other.id, timestamp, "shared_alias_in_upsert");
  }
  const cleanedName = collapseWs(name);
  if (cleanedName && isRelational(primary.canonical) && !isRelational(cleanedName)) {
    primary.canonical = cleanedName;
  }
  addAliases(primary, [cleanedName, ...aliases]);
  if (timestamp > primary.last_seen) primary.last_seen = timestamp;
  return primary;
}

export function applyAliasLink(
  state: GraphState,
  alias: string,
  sameAs: string,
  timestamp: string
): GraphEntity | null {
  const aClean = collapseWs(alias);
  const bClean = collapseWs(sameAs);
  if (!aClean || !bClean) return null;
  if (USER_ALIASES.has(normalizeAlias(aClean)) || USER_ALIASES.has(normalizeAlias(bClean))) {
    return null;
  }

  const entA = findEntityByAlias(state, aClean);
  const entB = findEntityByAlias(state, bClean);

  if (entA && entB) {
    const merged = mergeEntities(state, entA.id, entB.id, timestamp, "alias_assertion");
    addAliases(merged, [aClean, bClean]);
    return merged;
  }
  if (entA) {
    if (isRelational(entA.canonical) && !isRelational(bClean)) {
      entA.canonical = bClean;
    }
    addAliases(entA, [aClean, bClean]);
    if (timestamp > entA.last_seen) entA.last_seen = timestamp;
    return entA;
  }
  if (entB) {
    if (isRelational(entB.canonical) && !isRelational(aClean)) {
      entB.canonical = aClean;
    }
    addAliases(entB, [aClean, bClean]);
    if (timestamp > entB.last_seen) entB.last_seen = timestamp;
    return entB;
  }
  const canonical = isRelational(aClean) && !isRelational(bClean) ? bClean : aClean;
  return upsertEntity(state, canonical, "person", [aClean, bClean], timestamp);
}

export function assertFact(
  state: GraphState,
  subjectId: string,
  predicate: string,
  obj: string,
  sessionId: string,
  timestamp: string,
  negated: boolean = false
): GraphFact | null {
  const resolvedSubj = resolveRedirect(state, subjectId);
  const pred = canonicalPredicate(predicate);
  const cleanObj = collapseWs(obj);
  const normObj = normalizeObject(cleanObj);
  if (!pred || !normObj) return null;
  const card = cardinalityOf(pred);

  const active = state.facts.filter(
    (f) => f.subject === resolvedSubj && f.predicate === pred && f.status === "current"
  );

  if (negated) {
    for (const f of active) {
      if (normalizeObject(f.object) === normObj) {
        f.status = "retracted";
        f.valid_to = timestamp;
      }
    }
    return null;
  }

  for (const f of active) {
    if (normalizeObject(f.object) === normObj) {
      if (timestamp > f.last_confirmed) f.last_confirmed = timestamp;
      return f;
    }
  }

  state.counters.fact += 1;
  const newFact: GraphFact = {
    id: `x${state.counters.fact}`,
    subject: resolvedSubj,
    predicate: pred,
    object: cleanObj,
    cardinality: card,
    status: "current",
    valid_from: timestamp,
    valid_to: null,
    superseded_by: null,
    source_session: sessionId,
    last_confirmed: timestamp,
  };
  if (card === "single") {
    for (const old of active) {
      old.status = "superseded";
      old.valid_to = timestamp;
      old.superseded_by = newFact.id;
    }
  }
  state.facts.push(newFact);
  return newFact;
}

export function reconcileFactsAfterMerge(
  state: GraphState,
  subjectId: string,
  timestamp: string
): void {
  const resolvedSubj = resolveRedirect(state, subjectId);
  const byPred = new Map<string, GraphFact[]>();
  for (const f of state.facts) {
    if (f.subject === resolvedSubj && f.status === "current") {
      const list = byPred.get(f.predicate) ?? [];
      list.push(f);
      byPred.set(f.predicate, list);
    }
  }

  const compareFacts = (a: GraphFact, b: GraphFact): number => {
    if (a.valid_from !== b.valid_from) return a.valid_from.localeCompare(b.valid_from);
    if (a.last_confirmed !== b.last_confirmed)
      return a.last_confirmed.localeCompare(b.last_confirmed);
    return factNum(a.id) - factNum(b.id);
  };

  for (const [pred, group] of byPred.entries()) {
    if (group.length <= 1) continue;
    const byObj = new Map<string, GraphFact[]>();
    for (const f of group) {
      const k = normalizeObject(f.object);
      const arr = byObj.get(k) ?? [];
      arr.push(f);
      byObj.set(k, arr);
    }

    const survivors: GraphFact[] = [];
    for (const sameObj of byObj.values()) {
      sameObj.sort(compareFacts);
      const winner = sameObj[sameObj.length - 1]!;
      for (const dup of sameObj.slice(0, -1)) {
        dup.status = "superseded";
        dup.valid_to = winner.valid_from;
        dup.superseded_by = winner.id;
        if (dup.valid_from < winner.valid_from) {
          winner.valid_from = dup.valid_from;
        }
      }
      survivors.push(winner);
    }

    if (cardinalityOf(pred) === "single" && survivors.length > 1) {
      survivors.sort(compareFacts);
      const newest = survivors[survivors.length - 1]!;
      for (const older of survivors.slice(0, -1)) {
        older.status = "superseded";
        older.valid_to = newest.valid_from || timestamp;
        older.superseded_by = newest.id;
      }
    }
  }
}

export const ExtractedEntitySchema = z.object({
  ref: z.string().default(""),
  name: z.string(),
  type: EntityTypeSchema.default("person"),
  aliases: z.array(z.string()).default([]),
  matches_existing: z.string().nullable().optional(),
});

export const AliasLinkSchema = z.object({
  alias: z.string(),
  same_as: z.string(),
});

export const ExtractedFactSchema = z.object({
  subject: z.string(),
  predicate: z.string(),
  object: z.string(),
  negated: z.boolean().default(false),
});

export const ExtractionSchema = z.object({
  entities: z.array(ExtractedEntitySchema).default([]),
  alias_links: z.array(AliasLinkSchema).default([]),
  facts: z.array(ExtractedFactSchema).default([]),
});
export type Extraction = z.infer<typeof ExtractionSchema>;

export interface ConsolidationOpsSummary {
  newEntities: string[];
  aliasMerges: Array<{ from: string; into: string }>;
  newFacts: string[];
  superseded: string[];
}

export function applyExtraction(
  state: GraphState,
  extraction: Extraction,
  sessionId: string,
  timestamp: string
): ConsolidationOpsSummary {
  ensureUserNode(state, timestamp);
  const prevEntityIds = new Set(state.entities.map((e) => e.id));
  const prevMergeCount = state.merges.length;
  const prevFactIds = new Set(state.facts.map((f) => f.id));
  const prevSupersededIds = new Set(
    state.facts.filter((f) => f.status === "superseded").map((f) => f.id)
  );

  const refMap = new Map<string, string>([["user", USER_NODE_ID]]);
  for (const item of extraction.entities) {
    const ent = upsertEntity(
      state,
      item.name,
      item.type,
      item.aliases,
      timestamp,
      item.matches_existing
    );
    if (item.ref) {
      refMap.set(item.ref, ent.id);
      refMap.set(normalizeAlias(item.ref), ent.id);
    }
  }

  const touchedSubjects = new Set<string>();
  for (const link of extraction.alias_links) {
    const merged = applyAliasLink(state, link.alias, link.same_as, timestamp);
    if (merged) touchedSubjects.add(merged.id);
  }
  for (const sid of touchedSubjects) {
    reconcileFactsAfterMerge(state, sid, timestamp);
  }

  for (const ef of extraction.facts) {
    const raw = ef.subject.trim();
    const norm = normalizeAlias(raw);
    let subjId: string;
    if (USER_ALIASES.has(norm)) {
      ensureUserNode(state, timestamp);
      subjId = USER_NODE_ID;
    } else if (refMap.has(raw)) {
      subjId = resolveRedirect(state, refMap.get(raw)!);
    } else if (refMap.has(norm)) {
      subjId = resolveRedirect(state, refMap.get(norm)!);
    } else {
      const found = findEntityByAlias(state, raw);
      subjId = found ? found.id : upsertEntity(state, raw, "person", [raw], timestamp).id;
    }
    assertFact(state, subjId, ef.predicate, ef.object, sessionId, timestamp, ef.negated);
  }

  const newEntities = state.entities
    .filter((e) => !prevEntityIds.has(e.id) && e.id !== USER_NODE_ID)
    .map((e) => `${e.canonical} (${e.id})`);
  const aliasMerges = state.merges
    .slice(prevMergeCount)
    .map((m) => ({ from: m.from, into: m.into }));
  const newFacts = state.facts
    .filter((f) => !prevFactIds.has(f.id))
    .map((f) => `${f.subject} | ${f.predicate}: ${f.object}`);
  const superseded = state.facts
    .filter((f) => f.status === "superseded" && !prevSupersededIds.has(f.id))
    .map((f) => `${f.subject} | ${f.predicate}: ${f.object} (superseded by ${f.superseded_by})`);

  return { newEntities, aliasMerges, newFacts, superseded };
}

function containsAliasInQuery(query: string, alias: string): boolean {
  const normA = normalizeAlias(alias);
  if (!normA) return false;
  const escaped = normA.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const re = new RegExp(`(?<![a-z0-9])${escaped}(?![a-z0-9])`, "i");
  return re.test(collapseWs(query).toLowerCase());
}

export function retrieveGraphFacts(
  state: GraphState,
  query: string,
  maxFacts: number = 30
): string[] {
  if (state.facts.length === 0) return [];
  const byId = new Map(state.entities.map((e) => [e.id, e]));
  const matchedEntityIds = new Set<string>();
  for (const ent of state.entities) {
    if (ent.id === USER_NODE_ID) continue;
    const candidates = [ent.canonical, ...ent.aliases];
    if (candidates.some((c) => containsAliasInQuery(query, c))) {
      matchedEntityIds.add(ent.id);
    }
  }

  const qTokens = new Set(tokenize(query));
  const candidates = state.facts.filter(
    (f) => f.status === "current" || f.status === "superseded"
  );

  candidates.sort((a, b) => {
    const entityScore = (f: GraphFact) =>
      matchedEntityIds.size > 0
        ? matchedEntityIds.has(f.subject)
          ? 2
          : f.subject === USER_NODE_ID
          ? 1
          : 0
        : f.subject === USER_NODE_ID
        ? 2
        : 1;
    const ea = entityScore(a);
    const eb = entityScore(b);
    if (ea !== eb) return eb - ea;

    const ca = a.status === "current" ? 1 : 0;
    const cb = b.status === "current" ? 1 : 0;
    if (ca !== cb) return cb - ca;

    const overlap = (f: GraphFact) =>
      tokenize(`${f.predicate.replace(/_/g, " ")} ${f.object}`).filter((t) => qTokens.has(t))
        .length;
    const oa = overlap(a);
    const ob = overlap(b);
    if (oa !== ob) return ob - oa;

    return (b.last_confirmed || b.valid_from).localeCompare(a.last_confirmed || a.valid_from);
  });

  return candidates.slice(0, maxFacts).map((f) => {
    const ent = byId.get(f.subject);
    const subjName =
      !ent || ent.id === USER_NODE_ID
        ? "user"
        : `${ent.canonical} (aliases: ${ent.aliases.join(", ")})`;
    const date = f.valid_from.slice(0, 10);
    if (f.status === "current") {
      return `[CURRENT as of ${date}] ${subjName} | ${f.predicate}: ${f.object}`;
    }
    const end = f.valid_to ? f.valid_to.slice(0, 10) : "later";
    return `[SUPERSEDED ${date}..${end} - DO NOT USE AS CURRENT] ${subjName} | ${f.predicate}: ${f.object}`;
  });
}
