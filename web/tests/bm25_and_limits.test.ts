import { NextRequest } from "next/server";
import { beforeEach, describe, expect, it } from "vitest";
import { POST as chatPost } from "@/app/api/chat/route";
import { bm25Rank } from "@/lib/bm25";
import { checkRateLimit, resetRateLimitForTests } from "@/lib/rateLimit";
import { createSampleMemoryState } from "@/lib/storage";

describe("TypeScript BM25, rate limiter, and /api/chat guards", () => {
  beforeEach(() => {
    resetRateLimitForTests();
    delete process.env.LLM_PROVIDER;
  });

  it("ranks matching episode highest with BM25", () => {
    const docs = [
      "User likes running in the park every morning.",
      "My sister Priya loves Thai pad thai and lives in Toronto.",
      "Fixing a slow laptop and organizing files.",
    ];
    const hits = bm25Rank(docs, "What is Priya's favorite cuisine?", 3);
    expect(hits.length).toBeGreaterThan(0);
    expect(hits[0]?.index).toBe(1);
  });

  it("enforces per-minute sliding-window rate limits", () => {
    const ip = "203.0.113.10";
    for (let i = 0; i < 3; i++) {
      const dec = checkRateLimit(ip, 1000 + i * 10, 3, 50);
      expect(dec.allowed).toBe(true);
    }
    const blocked = checkRateLimit(ip, 1500, 3, 50);
    expect(blocked.allowed).toBe(false);
    expect(blocked.retryAfterSeconds).toBeGreaterThan(0);

    // After 61 seconds window clears
    const afterWindow = checkRateLimit(ip, 62_500, 3, 50);
    expect(afterWindow.allowed).toBe(true);
  });

  it("returns 413 for oversized payloads, 503 when LLM is unconfigured, and 429 when rate-limited", async () => {
    // 1. Oversized payload -> 413
    const huge = "x".repeat(110 * 1024);
    const req413 = new NextRequest("http://localhost/api/chat", {
      method: "POST",
      headers: { "content-type": "application/json", "x-forwarded-for": "10.0.0.1" },
      body: huge,
    });
    const res413 = await chatPost(req413);
    expect(res413.status).toBe(413);

    // 2. Valid payload without LLM_PROVIDER env -> 503
    const validBody = JSON.stringify({
      memory: createSampleMemoryState(),
      message: "What time of day do I prefer meetings?",
    });
    const req503 = new NextRequest("http://localhost/api/chat", {
      method: "POST",
      headers: { "content-type": "application/json", "x-forwarded-for": "10.0.0.2" },
      body: validBody,
    });
    const res503 = await chatPost(req503);
    expect(res503.status).toBe(503);

    // 3. Exceed 10 requests/min from same IP -> 429
    for (let i = 0; i < 10; i++) {
      await chatPost(
        new NextRequest("http://localhost/api/chat", {
          method: "POST",
          headers: { "content-type": "application/json", "x-forwarded-for": "10.0.0.99" },
          body: validBody,
        })
      );
    }
    const res429 = await chatPost(
      new NextRequest("http://localhost/api/chat", {
        method: "POST",
        headers: { "content-type": "application/json", "x-forwarded-for": "10.0.0.99" },
        body: validBody,
      })
    );
    expect(res429.status).toBe(429);
  });
});
