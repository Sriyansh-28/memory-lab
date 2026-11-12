import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { applyExtraction, ExtractionSchema } from "@/lib/graph";
import { GraphStateSchema } from "@/lib/schemas";

const fixturesDir = path.resolve(__dirname, "..", "..", "fixtures", "graph_ops");
const fixtureFiles = fs
  .readdirSync(fixturesDir)
  .filter((f) => f.endsWith(".json"))
  .sort();

describe("shared cross-language graph fixtures (fixtures/graph_ops/*.json)", () => {
  for (const file of fixtureFiles) {
    it(`matches Python output for ${file}`, () => {
      const raw = JSON.parse(
        fs.readFileSync(path.join(fixturesDir, file), "utf8")
      );
      const state = GraphStateSchema.parse({});
      for (const step of raw.steps) {
        const extraction = ExtractionSchema.parse(step.extraction);
        applyExtraction(state, extraction, step.session_id, step.timestamp);
      }

      expect(state.entities).toEqual(raw.expected.entities);
      expect(state.facts).toEqual(raw.expected.facts);
      expect(state.merges).toEqual(raw.expected.merges);
      expect(state.redirects).toEqual(raw.expected.redirects);
    });
  }
});
