"""The browser demo and the Python package must give the same answers."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from docqa.pipeline import DocQA  # noqa: E402


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_browser_engine_matches_python():
    subprocess.run([sys.executable, str(ROOT / "scripts/build_web_index.py")], check=True, capture_output=True)
    js = json.loads(subprocess.run(["node", str(ROOT / "tests/parity.mjs")], check=True, capture_output=True, text=True).stdout)
    qa = DocQA.from_folder(ROOT / "corpus", retriever="bm25")
    assert [[c.id, c.title, " ".join(c.tokens)] for c in qa.chunks] == js["chunks"]
    for item in js["answers"]:
        a = qa.ask(item["question"])
        assert a.answered == item["answered"], item["question"]
        assert abs(a.coverage - item["coverage"]) < 1e-3, item["question"]
        assert [f"{s.doc}|{s.title}" for s in a.sources] == item["sources"], item["question"]
        assert a.answer == item["answer"], item["question"]
        assert a.cited == item["cited"], item["question"]
