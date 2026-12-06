"""Tokenising, chunking and sentence splitting.

The tokenizer is deliberately simple and is mirrored exactly in the browser
demo (docs/app.js), so the Python and web versions retrieve the same chunks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been
    before being below between both but by can could did do does doing down during each
    few for from further had has have having he her here hers herself him himself his how
    i if in into is it its itself just me more most my myself no nor not now of off on
    once only or other our ours ourselves out over own same she should so some such than
    that the their theirs them themselves then there these they this those through to too
    under until up very was we were what when where which while who whom why will with
    would you your yours yourself yourselves tell show give please did does get got""".split()
)

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(])")
_TOKEN = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")


def stem(word: str) -> str:
    """A very light suffix stripper (plural / -ing / -ed), enough to match
    'dashboards' with 'dashboard' without a full stemmer."""
    for suf, min_len in (("ly", 7), ("ies", 5), ("ing", 6), ("ed", 5), ("es", 5), ("s", 4)):
        if word.endswith(suf) and len(word) >= min_len:
            if suf == "ies":
                return word[:-3] + "y"
            if suf == "es" and not word.endswith(("ses", "xes", "ches", "shes")):
                return word[:-1]
            return word[: -len(suf)]
    return word


def tokenize(text: str) -> list[str]:
    text = re.sub(r"'s\b", "", text.lower().replace("’", "'"))
    return [stem(t) for t in _TOKEN.findall(text) if t not in STOPWORDS and len(t) > 1]


@dataclass
class Chunk:
    id: str
    doc: str
    title: str
    text: str
    tokens: list[str] = field(default_factory=list, repr=False)


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """Split a markdown document into (heading path, body) sections."""
    sections: list[tuple[str, str]] = []
    path: list[str] = []
    body: list[str] = []

    def flush():
        text = "\n".join(body).strip()
        if text:
            sections.append((" › ".join(path) or "Introduction", text))
        body.clear()

    for line in markdown.splitlines():
        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            flush()
            level = len(m.group(1))
            path[:] = path[: level - 1] + [m.group(2).strip()]
        else:
            body.append(line)
    flush()
    return sections


def split_units(body: str) -> list[str]:
    """Break a section into readable units: one per bullet / table row / sentence."""
    units: list[str] = []
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        units += [u for u in _SENT.split(line) if u.strip()]
    return units


def chunk_document(doc_name: str, markdown: str, max_words: int = 120, overlap_units: int = 1) -> list[Chunk]:
    """Section-aware chunking. Each markdown section becomes one chunk; long
    sections are packed into chunks of about `max_words` words made of whole
    sentences / bullet points, overlapping by one unit so no fact is cut in half.
    The heading path is kept as the chunk title and is also indexed, so a
    question about 'the risk model' can match a section called 'The risk model'."""
    chunks: list[Chunk] = []

    def add(title: str, units: list[str]):
        text = "\n".join(units)
        # The section's own heading is indexed twice (a heading match is strong
        # evidence of relevance); the document title once.
        parts = title.split(" › ")
        heading, doc_title = parts[-1], parts[0] if len(parts) > 1 else ""
        tokens = tokenize(f"{doc_title} {heading} {heading} {text}")
        chunks.append(Chunk(f"{doc_name}#{len(chunks)}", doc_name, title, text, tokens))

    for title, body in split_sections(markdown):
        units = split_units(body)
        cur: list[str] = []
        for u in units:
            if cur and sum(len(x.split()) for x in cur) + len(u.split()) > max_words:
                add(title, cur)
                cur = cur[-overlap_units:] if overlap_units else []
            cur.append(u)
        if cur:
            add(title, cur)
    return chunks


SYNONYMS = [
    {"job", "role", "position", "work", "career"},
    {"study", "studied", "degree", "education", "university", "msc", "master", "masters"},
    {"undergraduate", "bachelor", "bsc", "degree"},
    {"money", "saving", "save", "cost", "loss", "profit"},
    {"blank", "missing", "empty"},
    {"lowest", "best", "smallest"},
    {"won", "win", "winner", "best", "top"},
    {"biggest", "main", "strongest", "top", "most"},
    {"driver", "factor", "cause", "reason", "signal"},
    {"faster", "speed", "speedup"},
    {"salary", "pay", "income"},
    {"accuracy", "accurate", "error", "mape"},
    {"skill", "tool", "toolkit"},
    {"contact", "reach", "email", "linkedin"},
    {"leave", "left", "leaver", "attrition", "quit"},
    {"certification", "certificate", "course", "training"},
]
_SYN = {}
for group in SYNONYMS:
    stems = {stem(w) for w in group}
    for w in stems:
        _SYN.setdefault(w, set()).update(stems)


def query_groups(question: str) -> list[tuple[str, set[str]]]:
    """One (word, variants) group per meaningful query word: the word itself plus
    close synonyms. A group counts as matched if any variant appears in a passage."""
    seen, groups = set(), []
    for t in tokenize(question):
        if t in seen:
            continue
        seen.add(t)
        groups.append((t, {t} | _SYN.get(t, set())))
    return groups


def split_sentences(text: str) -> list[str]:
    parts = [p.strip(" -*") for line in text.splitlines() for p in _SENT.split(line)]
    return [p for p in parts if len(p.split()) >= 3]
