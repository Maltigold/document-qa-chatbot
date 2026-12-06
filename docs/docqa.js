// Document Q&A engine for the browser: a line-for-line port of the Python
// package (src/docqa) using the BM25 retriever. tests/parity.mjs checks that
// both versions return the same passages and answers.

export const NO_ANSWER = "I couldn't find that in the documents. Try rephrasing, or ask about something they cover.";

export function makeEngine(config) {
  const STOP = new Set(config.stopwords);
  const SYN = new Map();
  for (const group of config.synonyms) {
    const stems = new Set(group.map(stem));
    for (const w of stems) {
      if (!SYN.has(w)) SYN.set(w, new Set());
      for (const s of stems) SYN.get(w).add(s);
    }
  }
  const SENT = /(?<=[.!?])\s+(?=[A-Z0-9“"(])/;
  const TOKEN = /[a-z0-9]+(?:[.'][a-z0-9]+)*/g;

  function stem(word) {
    for (const [suf, min] of [["ly", 7], ["ies", 5], ["ing", 6], ["ed", 5], ["es", 5], ["s", 4]]) {
      if (word.endsWith(suf) && word.length >= min) {
        if (suf === "ies") return word.slice(0, -3) + "y";
        if (suf === "es" && !/(ses|xes|ches|shes)$/.test(word)) return word.slice(0, -1);
        return word.slice(0, -suf.length);
      }
    }
    return word;
  }

  function tokenize(text) {
    text = text.toLowerCase().replace(/’/g, "'").replace(/'s\b/g, "");
    return (text.match(TOKEN) || []).filter((t) => !STOP.has(t) && t.length > 1).map(stem);
  }

  function queryGroups(q) {
    const seen = new Set(), groups = [];
    for (const t of tokenize(q)) {
      if (seen.has(t)) continue;
      seen.add(t);
      const g = new Set([t, ...(SYN.get(t) || [])]);
      groups.push([t, g]);
    }
    return groups;
  }

  function splitSections(md) {
    const sections = [], path = [];
    let body = [];
    const flush = () => {
      const text = body.join("\n").trim();
      if (text) sections.push([path.join(" › ") || "Introduction", text]);
      body = [];
    };
    for (const line of md.split(/\r?\n/)) {
      const m = line.match(/^(#{1,4})\s+(.*)/);
      if (m) {
        flush();
        const level = m[1].length;
        path.splice(level - 1, path.length, m[2].trim());
      } else body.push(line);
    }
    flush();
    return sections;
  }

  function splitUnits(body) {
    const units = [];
    for (let line of body.split(/\r?\n/)) {
      line = line.trim();
      if (!line) continue;
      for (const u of line.split(SENT)) if (u.trim()) units.push(u);
    }
    return units;
  }

  const words = (s) => s.split(/\s+/).filter(Boolean);

  function chunkDocument(doc, md, maxWords = 120, overlap = 1) {
    const chunks = [];
    const add = (title, units) => {
      const text = units.join("\n");
      const parts = title.split(" › ");
      const heading = parts[parts.length - 1], docTitle = parts.length > 1 ? parts[0] : "";
      chunks.push({ id: `${doc}#${chunks.length}`, doc, title, text, tokens: tokenize(`${docTitle} ${heading} ${heading} ${text}`) });
    };
    for (const [title, body] of splitSections(md)) {
      let cur = [];
      for (const u of splitUnits(body)) {
        const n = cur.reduce((a, x) => a + words(x).length, 0);
        if (cur.length && n + words(u).length > maxWords) {
          add(title, cur);
          cur = overlap ? cur.slice(-overlap) : [];
        }
        cur.push(u);
      }
      if (cur.length) add(title, cur);
    }
    return chunks;
  }

  function splitSentences(text) {
    const out = [];
    for (const line of text.split("\n"))
      for (const p of line.split(SENT)) {
        const s = p.replace(/^[ \-*]+|[ \-*]+$/g, "");
        if (words(s).length >= 3) out.push(s);
      }
    return out;
  }

  function build(documents, { minCoverage = 0.5, topK = 4 } = {}) {
    let chunks = [];
    for (const d of documents) chunks = chunks.concat(chunkDocument(d.name, d.text));
    if (!chunks.length) throw new Error("No text found in the documents");
    const k1 = 1.5, b = 0.75, N = chunks.length;
    const tfs = chunks.map((c) => {
      const m = new Map();
      for (const t of c.tokens) m.set(t, (m.get(t) || 0) + 1);
      return m;
    });
    const lens = chunks.map((c) => c.tokens.length);
    const avgdl = lens.reduce((a, x) => a + x, 0) / N;
    const df = new Map();
    for (const tf of tfs) for (const t of tf.keys()) df.set(t, (df.get(t) || 0) + 1);
    const idf = new Map();
    for (const [t, d] of df) idf.set(t, Math.log(1 + (N - d + 0.5) / (d + 0.5)));
    const idfOf = (t) => (idf.has(t) ? idf.get(t) : Math.log(1 + N / 0.5));

    function scores(q) {
      const groups = queryGroups(q);
      return tfs.map((tf, i) => {
        const norm = k1 * (1 - b + (b * lens[i]) / avgdl);
        let total = 0;
        for (const [orig, g] of groups) {
          let best = 0;
          for (const t of [...g].sort()) {
            const f = tf.get(t);
            if (f) best = Math.max(best, (t === orig ? 1 : 0.7) * idf.get(t) * f * (k1 + 1) / (f + norm));
          }
          total += best;
        }
        return total;
      });
    }

    function retrieve(q, k = topK) {
      const s = scores(q);
      return s.map((v, i) => [i, v]).sort((a, b2) => b2[1] - a[1]).slice(0, k)
        .filter(([, v]) => v > 0).map(([i, v]) => [chunks[i], v]);
    }

    function groupOverlap(q, tokens) {
      let total = 0;
      for (const [orig, g] of queryGroups(q)) {
        const w = idfOf(orig);
        if (tokens.has(orig)) total += w;
        else if ([...g].some((t) => tokens.has(t))) total += 0.7 * w;
      }
      return total;
    }
    const groupTotal = (q) => queryGroups(q).reduce((a, [orig]) => a + idfOf(orig), 0);
    const coverage = (q, tokens) => groupOverlap(q, tokens) / Math.max(groupTotal(q), 1e-9);

    const NUMERIC_Q = /\b(how (many|much|accurate|long|fast)|percent|percentage|rate|auc|accuracy|cost|forecast|speed|share|number)\b/i;
    const TECHNICAL = /[\w-]+\/[\w./-]+|\.(csv|pbix|py|json)\b|=|DAX measures|Visuals:/;

    function extractive(q, hits, n = 3) {
      const wantsNumber = NUMERIC_Q.test(q);
      const scored = [], seen = new Set(), byChunk = [];
      hits.slice(0, 3).forEach(([chunk], rank) => {
        const sents = splitSentences(chunk.text);
        byChunk.push(sents);
        const parts = chunk.title.split(" › ");
        const titleTokens = new Set(tokenize(parts[parts.length - 1]));
        sents.forEach((sent, pos) => {
          const key = sent.toLowerCase();
          if (seen.has(key) || sent.endsWith("?")) return;
          seen.add(key);
          const own = new Set(tokenize(sent));
          let s = groupOverlap(q, new Set([...own, ...titleTokens])) + 0.2 * groupOverlap(q, own);
          if (wantsNumber && /\d/.test(sent)) s *= 1.3;
          if (TECHNICAL.test(sent)) s = 0;
          scored.push([s / (1 + 0.4 * rank), rank, pos, sent]);
        });
      });
      if (!scored.length) return [NO_ANSWER, []];
      const top = Math.max(...scored.map((x) => x[0]));
      if (top <= 0) return [NO_ANSWER, []];
      const best = scored.filter((x) => x[0] >= 0.6 * top).sort((a, b2) => b2[0] - a[0]).slice(0, n);
      const picked = new Map(best.map(([, r, p]) => [`${r}:${p}`, [r, p]]));
      for (const [, r, p, sent] of best)
        if (words(sent).length < 10 && p + 1 < byChunk[r].length && !picked.has(`${r}:${p + 1}`)) picked.set(`${r}:${p + 1}`, [r, p + 1]);
      const order = [...picked.values()].sort((a, b2) => a[0] - b2[0] || a[1] - b2[1]);
      const text = order.map(([r, p]) => byChunk[r][p].replace(/\.+$/, "") + ".").join(" ");
      return [text, [...new Set(order.map(([r]) => r))].sort((a, b2) => a - b2)];
    }

    function ask(q) {
      const hits = retrieve(q);
      const sources = hits.map(([c, s]) => ({ doc: c.doc, title: c.title, text: c.text, score: Math.round(s * 1e4) / 1e4 }));
      const toks = new Set(hits.slice(0, 3).flatMap(([c]) => c.tokens));
      const cov = hits.length ? coverage(q, toks) : 0;
      if (!hits.length || cov < minCoverage)
        return { question: q, answer: NO_ANSWER, answered: false, coverage: Math.round(cov * 1e3) / 1e3, sources, cited: [] };
      const [text, cited] = extractive(q, hits);
      return { question: q, answer: text, answered: text !== NO_ANSWER, coverage: Math.round(cov * 1e3) / 1e3, sources, cited };
    }

    return { chunks, retrieve, ask };
  }

  return { build, tokenize, chunkDocument };
}
