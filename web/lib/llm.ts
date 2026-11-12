/**
 * Server-side OpenAI-compatible LLM client for /api/chat and /api/consolidate.
 * Reads LLM_PROVIDER, LLM_MODEL, and provider API keys strictly from process.env.
 */

export interface ChatTurn {
  role: "system" | "user" | "assistant";
  content: string;
}

export class LLMNotConfiguredError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "LLMNotConfiguredError";
  }
}

interface ProviderConfig {
  provider: string;
  model: string;
  baseUrl: string;
  apiKey: string;
  supportsJsonMode: boolean;
}

const DEFAULT_MODELS: Record<string, string> = {
  gemini: "gemini-2.0-flash",
  groq: "llama-3.3-70b-versatile",
  openrouter: "openai/gpt-4o-mini",
  openai_compatible: "local-model",
};

export function resolveProviderConfig(): ProviderConfig {
  const provider = (process.env.LLM_PROVIDER || "").trim().toLowerCase();
  if (!provider) {
    throw new LLMNotConfiguredError(
      "Demo not configured: LLM_PROVIDER environment variable is not set."
    );
  }
  const model = (process.env.LLM_MODEL || DEFAULT_MODELS[provider] || "").trim();
  if (!model) {
    throw new LLMNotConfiguredError(
      `Demo not configured: LLM_MODEL is not set for provider "${provider}".`
    );
  }

  if (provider === "gemini") {
    const apiKey = (process.env.GEMINI_API_KEY || "").trim();
    if (!apiKey) {
      throw new LLMNotConfiguredError("Demo not configured: GEMINI_API_KEY is not set.");
    }
    return {
      provider,
      model,
      baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
      apiKey,
      supportsJsonMode: true,
    };
  }

  if (provider === "groq") {
    const apiKey = (process.env.GROQ_API_KEY || "").trim();
    if (!apiKey) {
      throw new LLMNotConfiguredError("Demo not configured: GROQ_API_KEY is not set.");
    }
    return {
      provider,
      model,
      baseUrl: "https://api.groq.com/openai/v1",
      apiKey,
      supportsJsonMode: true,
    };
  }

  if (provider === "openrouter") {
    const apiKey = (process.env.OPENROUTER_API_KEY || "").trim();
    if (!apiKey) {
      throw new LLMNotConfiguredError("Demo not configured: OPENROUTER_API_KEY is not set.");
    }
    return {
      provider,
      model,
      baseUrl: "https://openrouter.ai/api/v1",
      apiKey,
      supportsJsonMode: true,
    };
  }

  if (provider === "openai_compatible") {
    const baseUrl = (process.env.LOCAL_LLM_BASE_URL || "").trim().replace(/\/+$/, "");
    if (!baseUrl) {
      throw new LLMNotConfiguredError(
        "Demo not configured: LOCAL_LLM_BASE_URL is not set for openai_compatible."
      );
    }
    const apiKey = (process.env.LOCAL_LLM_API_KEY || "not-needed").trim();
    return {
      provider,
      model,
      baseUrl,
      apiKey,
      supportsJsonMode: true,
    };
  }

  throw new LLMNotConfiguredError(
    `Demo not configured: unsupported LLM_PROVIDER "${provider}".`
  );
}

export async function callLLM(
  messages: ChatTurn[],
  options: { maxTokens: number; temperature?: number; jsonMode?: boolean }
): Promise<string> {
  const cfg = resolveProviderConfig();
  const body: Record<string, unknown> = {
    model: cfg.model,
    messages,
    temperature: options.temperature ?? 0.2,
    max_tokens: options.maxTokens,
  };
  if (options.jsonMode && cfg.supportsJsonMode) {
    body.response_format = { type: "json_object" };
  }

  const res = await fetch(`${cfg.baseUrl}/chat/completions`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${cfg.apiKey}`,
    },
    body: JSON.stringify(body),
  });

  if (!res.ok) {
    const detail = await res.text().catch(() => "");
    throw new Error(`LLM upstream error (${res.status}): ${detail.slice(0, 200)}`);
  }

  const data = (await res.json()) as {
    choices?: Array<{ message?: { content?: string | null } }>;
  };
  return (data.choices?.[0]?.message?.content ?? "").trim();
}

export function parseJsonLoose(text: string): unknown {
  const trimmed = text.trim();
  try {
    return JSON.parse(trimmed);
  } catch {
    // continue
  }
  const fenceMatch = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/);
  if (fenceMatch?.[1]) {
    try {
      return JSON.parse(fenceMatch[1]);
    } catch {
      // continue
    }
  }
  const start = trimmed.indexOf("{");
  const end = trimmed.lastIndexOf("}");
  if (start !== -1 && end > start) {
    return JSON.parse(trimmed.slice(start, end + 1));
  }
  throw new Error("No valid JSON object found in LLM output");
}
