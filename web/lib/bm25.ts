/**
 * Dependency-free Okapi BM25 implementation in TypeScript (k1=1.5, b=0.75).
 * Mirrors the tokenization and stopword filtering of `research/src/memlab/retrieval/bm25.py`.
 */

const STOPWORDS = new Set(
  "a an the and or but if of to in on at for with by from as is are was were be been being it its this that these those i me my you your we our he she they them his her their do does did so not no can could would should will just about what which who whom how when where why".split(
    " "
  )
);

export function tokenize(text: string): string[] {
  const matches = text.toLowerCase().match(/[a-z0-9]+/g);
  if (!matches) return [];
  return matches.filter((t) => !STOPWORDS.has(t));
}

export interface BM25Hit {
  index: number;
  score: number;
}

export function bm25Rank(
  docs: string[],
  query: string,
  topK: number = 5,
  k1: number = 1.5,
  b: number = 0.75
): BM25Hit[] {
  if (docs.length === 0) return [];
  const qTokens = tokenize(query);
  if (qTokens.length === 0) return [];

  const tokenizedDocs = docs.map((d) => {
    const toks = tokenize(d);
    return toks.length > 0 ? toks : ["<empty>"];
  });

  const N = tokenizedDocs.length;
  const docLengths = tokenizedDocs.map((d) => d.length);
  const avgdl = docLengths.reduce((acc, n) => acc + n, 0) / N;

  // Document frequency per term
  const df = new Map<string, number>();
  const termFreqs: Array<Map<string, number>> = [];

  for (const toks of tokenizedDocs) {
    const tf = new Map<string, number>();
    for (const tok of toks) {
      tf.set(tok, (tf.get(tok) ?? 0) + 1);
    }
    termFreqs.push(tf);
    for (const uniq of tf.keys()) {
      df.set(uniq, (df.get(uniq) ?? 0) + 1);
    }
  }

  // Robertson-Sparck Jones IDF as in rank_bm25 BM25Okapi: log((N - n + 0.5) / (n + 0.5) + 1)
  const idf = new Map<string, number>();
  for (const [term, n] of df.entries()) {
    idf.set(term, Math.log((N - n + 0.5) / (n + 0.5) + 1));
  }

  const hits: BM25Hit[] = [];
  for (let i = 0; i < N; i++) {
    const tf = termFreqs[i]!;
    const dl = docLengths[i]!;
    let score = 0;
    for (const q of qTokens) {
      const freq = tf.get(q) ?? 0;
      if (freq === 0) continue;
      const termIdf = idf.get(q) ?? 0;
      const denom = freq + k1 * (1 - b + b * (dl / avgdl));
      score += termIdf * ((freq * (k1 + 1)) / denom);
    }
    if (score > 0) {
      hits.push({ index: i, score: Number(score.toFixed(6)) });
    }
  }

  hits.sort((a, bHit) => {
    if (bHit.score !== a.score) return bHit.score - a.score;
    return a.index - bHit.index;
  });

  return hits.slice(0, topK);
}
