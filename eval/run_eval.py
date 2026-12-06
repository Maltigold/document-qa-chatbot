"""Evaluate retrieval and answering on a hand-written question set.

    python eval/run_eval.py

Retrieval: for each answerable question, does the right document come back?
  Hit@1, Hit@3 and MRR (mean reciprocal rank of the first correct passage).
Answering: is the expected fact in the answer, and does the bot correctly say
  "I couldn't find that" for questions the documents can't answer?
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from docqa.pipeline import DocQA  # noqa: E402

NAMES = {"bm25": "BM25", "tfidf": "TF-IDF", "lsa": "LSA (dense)", "hybrid": "Hybrid (BM25 + LSA)"}


def load(split: str):
    path = ROOT / f"eval/questions_{split}.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def retrieval_metrics(qa: DocQA, qs):
    h1 = h3 = rr = 0.0
    for q in qs:
        # A passage counts as correct if it is from the right document AND
        # contains the expected fact, so this is stricter than document-level.
        hits = qa.retrieve(q["question"], k=10)
        good = [i for i, (c, _) in enumerate(hits)
                if c.doc == q["doc"] and q["answer_contains"].lower() in c.text.lower()]
        rank = good[0] + 1 if good else None
        h1 += rank == 1
        h3 += bool(rank and rank <= 3)
        rr += 1 / rank if rank else 0
    n = len(qs)
    return h1 / n, h3 / n, rr / n


def answer_metrics(qa: DocQA, answerable, unanswerable):
    correct = refused = 0
    for q in answerable:
        a = qa.ask(q["question"])
        refused += not a.answered
        correct += a.answered and q["answer_contains"].lower() in a.answer.lower()
    right_refusals = sum(not qa.ask(q["question"]).answered for q in unanswerable)
    return correct / len(answerable), refused / len(answerable), right_refusals / len(unanswerable)


def evaluate(split: str):
    qs = load(split)
    answerable = [q for q in qs if q["doc"]]
    unanswerable = [q for q in qs if not q["doc"]]
    rows = []
    for key, name in NAMES.items():
        qa = DocQA.from_folder(ROOT / "corpus", retriever=key)
        h1, h3, mrr = retrieval_metrics(qa, answerable)
        acc, false_ref, true_ref = answer_metrics(qa, answerable, unanswerable)
        rows.append(dict(split=split, retriever=name, hit_at_1=round(h1, 3), hit_at_3=round(h3, 3), mrr=round(mrr, 3),
                         answer_accuracy=round(acc, 3), false_refusal_rate=round(false_ref, 3),
                         correct_refusal_rate=round(true_ref, 3)))
        print(rows[-1])
    return rows, answerable, unanswerable


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    figs = ROOT / "reports/figures"
    figs.mkdir(parents=True, exist_ok=True)

    dev_rows, answerable, unanswerable = evaluate("dev")
    test_rows, n_test, _ = evaluate("test")
    with open(ROOT / "results/retrieval_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=dev_rows[0].keys())
        w.writeheader()
        w.writerows(dev_rows + test_rows)
    rows = test_rows

    # Threshold sweep for the "I don't know" decision, on the DEV set only
    # (the test set is never used to choose settings)
    sweep = []
    for t in [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7]:
        qa = DocQA.from_folder(ROOT / "corpus", retriever="hybrid", min_coverage=t)
        acc, false_ref, true_ref = answer_metrics(qa, answerable, unanswerable)
        sweep.append(dict(min_coverage=t, answer_accuracy=round(acc, 3), false_refusal_rate=round(false_ref, 3),
                          correct_refusal_rate=round(true_ref, 3)))
        print(sweep[-1])
    with open(ROOT / "results/threshold_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sweep[0].keys())
        w.writeheader()
        w.writerows(sweep)

    # Charts
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8, 4))
    metrics = [("hit_at_1", "Hit@1"), ("hit_at_3", "Hit@3"), ("mrr", "MRR")]
    colors = ["#4F6FFF", "#22D3EE", "#F5B14C"]
    width = 0.25
    for j, (m, label) in enumerate(metrics):
        xs = [i + (j - 1) * width for i in range(len(rows))]
        bars = ax.bar(xs, [r[m] for r in rows], width, label=label, color=colors[j])
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(range(len(rows)), [r["retriever"] for r in rows])
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Score (higher is better)")
    ax.set_title(f"Finding the passage with the answer: {len(n_test)} held-out questions")
    ax.legend(frameon=False, ncol=3, loc="upper center")
    fig.tight_layout()
    fig.savefig(figs / "retrieval_comparison.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 4))
    ts = [s["min_coverage"] for s in sweep]
    ax.plot(ts, [s["answer_accuracy"] for s in sweep], "o-", color="#4F6FFF", label="Answerable questions answered correctly")
    ax.plot(ts, [s["correct_refusal_rate"] for s in sweep], "s-", color="#F5B14C", label="Unanswerable questions correctly refused")
    ax.axvline(0.5, color="#888", ls="--", lw=1)
    ax.text(0.505, 0.35, "default 0.5", color="#666", fontsize=8)
    ax.set_xlabel("Minimum question coverage needed to answer")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("When should the bot say \"I couldn't find that\"? (dev set)")
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(figs / "refusal_threshold.png", dpi=150)


if __name__ == "__main__":
    main()
