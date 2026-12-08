import importlib.util
import sys
import types
from pathlib import Path

_path = Path(__file__).resolve().parents[1] / "experiments" / "00_prepare_sample.py"
_spec = importlib.util.spec_from_file_location("prepare_sample", _path)
prepare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prepare)


def test_caps_passages_per_article(monkeypatch):
    rows = [{"id": f"{t}{i}", "title": t, "context": f"{t} context {i}"}
            for t in ("A", "B", "C") for i in range(5)]
    rows.insert(1, {"id": "dup", "title": "A", "context": "A context 0"})
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda *a, **k: iter(rows)
    monkeypatch.setitem(sys.modules, "datasets", fake)
    out = prepare.from_squad(5, per_title=2)
    assert [p["id"] for p in out] == ["A0", "A1", "B0", "B1", "C0"]
    assert out[2] == {"id": "B0", "text": "B context 0", "title": "B"}
