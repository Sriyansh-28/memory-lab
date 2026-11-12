import { z } from "zod";

export const MetricRowSchema = z.object({
  system: z.string(),
  probe_type: z.string(),
  mean: z.number(),
  std: z.number(),
  per_seed: z.array(z.number()),
  n_seeds: z.number(),
  n_probes: z.number(),
});

export const SignificanceRowSchema = z.object({
  probe_type: z.string(),
  system_a: z.string(),
  system_b: z.string(),
  unit: z.string(),
  n_pairs: z.number(),
  n_nonzero: z.number(),
  underpowered: z.boolean().optional(),
  mean_diff: z.number(),
  statistic: z.number(),
  p_value: z.number(),
  p_holm: z.number(),
  rank_biserial: z.number(),
  zero_method: z.string(),
});

export const JudgeAgreementSchema = z
  .object({
    n: z.number(),
    percent_agreement: z.number(),
    cohens_kappa: z.number(),
    labelled_at: z.string(),
  })
  .nullable();

export const ResultsSummarySchema = z.object({
  schema_version: z.number(),
  experiment: z.string(),
  run_id: z.string().optional(),
  created_at: z.string(),
  git_commit: z.string().optional(),
  config: z.record(z.unknown()).optional(),
  models: z.record(z.string()),
  seeds: z.array(z.number()),
  n_personas_per_seed: z.number(),
  n_sessions: z.number(),
  memory_budget_tokens: z.number(),
  systems: z.array(z.string()),
  probe_types: z.array(z.string()),
  n_probes: z.record(z.number()),
  excluded_probes: z
    .object({
      count: z.number(),
      reasons: z.record(z.number()),
    })
    .optional(),
  metrics: z.array(MetricRowSchema),
  significance: z.array(SignificanceRowSchema),
  scoring: z.object({
    total_evaluations: z.number().optional(),
    deterministic_count: z.number().optional(),
    judge_count: z.number().optional(),
    deterministic_share: z.number(),
    judge_share: z.number(),
    judge_sample_size: z.number().optional(),
    judge_agreement: JudgeAgreementSchema,
  }),
});

export type MetricRow = z.infer<typeof MetricRowSchema>;
export type SignificanceRow = z.infer<typeof SignificanceRowSchema>;
export type ResultsSummary = z.infer<typeof ResultsSummarySchema>;

// Shared Memory Graph & Demo State Schemas (mirrored with Python research/src/memlab/schemas.py)

export const EntityTypeSchema = z.enum([
  "user",
  "person",
  "place",
  "organization",
  "thing",
  "other",
]);
export type EntityType = z.infer<typeof EntityTypeSchema>;

export const FactStatusSchema = z.enum(["current", "superseded", "retracted"]);
export type FactStatus = z.infer<typeof FactStatusSchema>;

export const GraphEntitySchema = z.object({
  id: z.string().max(64),
  type: EntityTypeSchema,
  canonical: z.string().max(120),
  aliases: z.array(z.string().max(120)).max(30),
  first_seen: z.string().max(64),
  last_seen: z.string().max(64),
});
export type GraphEntity = z.infer<typeof GraphEntitySchema>;

export const GraphFactSchema = z.object({
  id: z.string().max(64),
  subject: z.string().max(64),
  predicate: z.string().max(80),
  object: z.string().max(240),
  cardinality: z.enum(["single", "multi"]),
  status: FactStatusSchema,
  valid_from: z.string().max(64),
  valid_to: z.string().max(64).nullable(),
  superseded_by: z.string().max(64).nullable(),
  source_session: z.string().max(64),
  last_confirmed: z.string().max(64),
});
export type GraphFact = z.infer<typeof GraphFactSchema>;

export const GraphMergeSchema = z.object({
  from: z.string().max(64),
  into: z.string().max(64),
  at: z.string().max(64),
  reason: z.string().max(120),
});
export type GraphMerge = z.infer<typeof GraphMergeSchema>;

export const GraphStateSchema = z.object({
  schema_version: z.literal(1).default(1),
  entities: z.array(GraphEntitySchema).max(150).default([]),
  facts: z.array(GraphFactSchema).max(400).default([]),
  merges: z.array(GraphMergeSchema).max(200).default([]),
  redirects: z.record(z.string().max(64)).default({}),
  counters: z
    .object({
      entity: z.number().int().nonnegative().default(0),
      fact: z.number().int().nonnegative().default(0),
    })
    .default({ entity: 0, fact: 0 }),
});
export type GraphState = z.infer<typeof GraphStateSchema>;

export const EpisodeSchema = z.object({
  id: z.string().max(64),
  sessionId: z.string().max(64),
  startedAt: z.string().max(64),
  text: z.string().max(4000),
});
export type Episode = z.infer<typeof EpisodeSchema>;

export const ChatMessageSchema = z.object({
  role: z.enum(["user", "assistant"]),
  content: z.string().max(2000),
  timestamp: z.string().max(64).optional(),
});
export type ChatMessage = z.infer<typeof ChatMessageSchema>;

export const MemoryStateSchema = z.object({
  schema_version: z.literal(1).default(1),
  episodes: z.array(EpisodeSchema).max(200).default([]),
  graph: GraphStateSchema.default({
    schema_version: 1,
    entities: [],
    facts: [],
    merges: [],
    redirects: {},
    counters: { entity: 0, fact: 0 },
  }),
  currentSession: z.object({
    id: z.string().max(64),
    startedAt: z.string().max(64),
    messages: z.array(ChatMessageSchema).max(30).default([]),
  }),
});
export type MemoryState = z.infer<typeof MemoryStateSchema>;
