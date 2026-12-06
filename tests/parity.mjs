// Runs the browser engine (docs/docqa.js) over the evaluation questions and
// prints JSON, so tests/test_parity.py can compare it with the Python engine.
import { readFileSync } from "node:fs";
import { makeEngine } from "../docs/docqa.js";

const root = new URL("..", import.meta.url);
const data = JSON.parse(readFileSync(new URL("docs/corpus.json", root), "utf8"));
const engine = makeEngine(data.config).build(data.documents);
const out = [];
for (const split of ["dev", "test"]) {
  for (const line of readFileSync(new URL(`eval/questions_${split}.jsonl`, root), "utf8").split("\n")) {
    if (!line.trim()) continue;
    const q = JSON.parse(line).question;
    const a = engine.ask(q);
    out.push({ question: q, answer: a.answer, answered: a.answered, coverage: a.coverage, cited: a.cited, sources: a.sources.map((s) => s.doc + "|" + s.title) });
  }
}
console.log(JSON.stringify({ chunks: engine.chunks.map((c) => [c.id, c.title, c.tokens.join(" ")]), answers: out }));
