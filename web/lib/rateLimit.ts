import { LIMITS } from "@/lib/limits";

interface Bucket {
  minuteTimestamps: number[];
  dayTimestamps: number[];
}

const MINUTE_MS = 60 * 1000;
const DAY_MS = 24 * 60 * 60 * 1000;

const buckets = new Map<string, Bucket>();

export interface RateLimitDecision {
  allowed: boolean;
  retryAfterSeconds: number;
  remainingMinute: number;
  remainingDay: number;
}

/**
 * Best-effort in-memory sliding-window rate limiter per client IP.
 * Stateless across serverless instance cold starts; documented in /method and README.
 */
export function checkRateLimit(
  ip: string,
  nowMs: number = Date.now(),
  perMinute: number = LIMITS.RATE_LIMIT_PER_MINUTE,
  perDay: number = LIMITS.RATE_LIMIT_PER_DAY
): RateLimitDecision {
  const key = ip.trim() || "unknown";
  let bucket = buckets.get(key);
  if (!bucket) {
    bucket = { minuteTimestamps: [], dayTimestamps: [] };
    buckets.set(key, bucket);
  }

  bucket.minuteTimestamps = bucket.minuteTimestamps.filter((t) => nowMs - t < MINUTE_MS);
  bucket.dayTimestamps = bucket.dayTimestamps.filter((t) => nowMs - t < DAY_MS);

  if (bucket.minuteTimestamps.length >= perMinute) {
    const oldest = bucket.minuteTimestamps[0] ?? nowMs;
    const retryAfterSeconds = Math.max(1, Math.ceil((MINUTE_MS - (nowMs - oldest)) / 1000));
    return {
      allowed: false,
      retryAfterSeconds,
      remainingMinute: 0,
      remainingDay: Math.max(0, perDay - bucket.dayTimestamps.length),
    };
  }

  if (bucket.dayTimestamps.length >= perDay) {
    const oldest = bucket.dayTimestamps[0] ?? nowMs;
    const retryAfterSeconds = Math.max(1, Math.ceil((DAY_MS - (nowMs - oldest)) / 1000));
    return {
      allowed: false,
      retryAfterSeconds,
      remainingMinute: Math.max(0, perMinute - bucket.minuteTimestamps.length),
      remainingDay: 0,
    };
  }

  bucket.minuteTimestamps.push(nowMs);
  bucket.dayTimestamps.push(nowMs);

  return {
    allowed: true,
    retryAfterSeconds: 0,
    remainingMinute: Math.max(0, perMinute - bucket.minuteTimestamps.length),
    remainingDay: Math.max(0, perDay - bucket.dayTimestamps.length),
  };
}

export function resetRateLimitForTests(): void {
  buckets.clear();
}

export function extractClientIp(headers: Headers): string {
  const forwarded = headers.get("x-forwarded-for");
  if (forwarded) {
    const first = forwarded.split(",")[0]?.trim();
    if (first) return first;
  }
  const realIp = headers.get("x-real-ip")?.trim();
  return realIp || "127.0.0.1";
}
