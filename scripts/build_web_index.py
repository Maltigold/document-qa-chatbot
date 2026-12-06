"""Export the corpus and text settings for the browser demo (docs/corpus.json)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from docqa.pipeline import read_document  # noqa: E402
from docqa.text import STOPWORDS, SYNONYMS  # noqa: E402

TITLES = {}
docs = []
for p in sorted((ROOT / "corpus").iterdir()):
    if p.suffix.lower() in {".md", ".txt", ".pdf"}:
        text = read_document(p)
        first = next((l[2:].strip() for l in text.splitlines() if l.startswith("# ")), p.stem)
        docs.append({"name": p.stem, "title": first, "text": text})
config = {"stopwords": sorted(STOPWORDS), "synonyms": [sorted(g) for g in SYNONYMS]}
out = ROOT / "docs/corpus.json"
out.write_text(json.dumps({"config": config, "documents": docs}, ensure_ascii=False))
print(f"wrote {out} ({len(docs)} documents, {out.stat().st_size // 1024} KB)")
