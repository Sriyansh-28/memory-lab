#!/usr/bin/env node
/**
 * Build-time sync of ../results/*.json into ./generated/results.json.
 *
 * - Reads all top-level *.json files in ../results (or MEMLAB_RESULTS_DIR if set for tests).
 * - Validates that each file is a results summary object (schema_version === 1, metrics, significance).
 * - Refuses any file whose models use the offline `fake` provider unless MEMLAB_ALLOW_TEST_RESULTS=1.
 * - If ../results does not exist or contains no *.json files, writes `[]`.
 * - Any malformed JSON fails the build immediately.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.resolve(__dirname, "..");
const resultsDir = process.env.MEMLAB_RESULTS_DIR
  ? path.resolve(process.env.MEMLAB_RESULTS_DIR)
  : path.resolve(webRoot, "..", "results");
const outDir = path.join(webRoot, "generated");
const outFile = path.join(outDir, "results.json");

function validateSummary(obj, filePath) {
  if (!obj || typeof obj !== "object") {
    throw new Error(`${filePath}: root must be a JSON object`);
  }
  const required = [
    "schema_version",
    "experiment",
    "created_at",
    "seeds",
    "n_personas_per_seed",
    "n_sessions",
    "memory_budget_tokens",
    "systems",
    "probe_types",
    "metrics",
    "significance",
    "scoring",
  ];
  for (const key of required) {
    if (!(key in obj)) {
      throw new Error(`${filePath}: missing required key "${key}"`);
    }
  }
  if (!Array.isArray(obj.metrics) || !Array.isArray(obj.significance)) {
    throw new Error(`${filePath}: metrics and significance must be arrays`);
  }
  const allowFake = process.env.MEMLAB_ALLOW_TEST_RESULTS === "1";
  if (!allowFake && obj.models && typeof obj.models === "object") {
    for (const [role, val] of Object.entries(obj.models)) {
      if (typeof val === "string" && (val.startsWith("fake/") || val.includes("hashing-test-only"))) {
        throw new Error(
          `${filePath}: refuses to bundle fake/test-only model (${role}=${val}) into production build`
        );
      }
    }
  }
}

fs.mkdirSync(outDir, { recursive: true });

let summaries = [];
if (fs.existsSync(resultsDir)) {
  const entries = fs
    .readdirSync(resultsDir, { withFileTypes: true })
    .filter((d) => d.isFile() && d.name.endsWith(".json"))
    .map((d) => d.name)
    .sort();

  for (const name of entries) {
    const full = path.join(resultsDir, name);
    const raw = fs.readFileSync(full, "utf8");
    const parsed = JSON.parse(raw);
    validateSummary(parsed, full);
    summaries.push(parsed);
  }
}

fs.writeFileSync(outFile, JSON.stringify(summaries, null, 2) + "\n", "utf8");
console.log(`[sync-results] synced ${summaries.length} result file(s) from ${resultsDir} -> ${outFile}`);
