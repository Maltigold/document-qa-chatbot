"""Chat with a folder of documents in the terminal.

    python -m docqa.cli corpus
    python -m docqa.cli path/to/your/docs --llm
"""
import argparse

from .pipeline import DocQA


def main():
    ap = argparse.ArgumentParser(description="Ask questions about a folder of .md, .txt or .pdf files")
    ap.add_argument("folder")
    ap.add_argument("--retriever", default="hybrid", choices=["bm25", "tfidf", "lsa", "hybrid"])
    ap.add_argument("--llm", action="store_true", help="write answers with Claude (needs ANTHROPIC_API_KEY)")
    args = ap.parse_args()
    qa = DocQA.from_folder(args.folder, retriever=args.retriever)
    print(f"Loaded {len({c.doc for c in qa.chunks})} documents ({len(qa.chunks)} passages). Ask a question, or press Enter to quit.")
    while True:
        q = input("\n> ").strip()
        if not q:
            break
        a = qa.ask(q, use_llm=args.llm)
        print("\n" + a.answer)
        if a.answered:
            print("\nSources: " + "; ".join(dict.fromkeys(f"{s.doc} › {s.title.split(' › ')[-1]}" for s in a.sources[:3])))


if __name__ == "__main__":
    main()
