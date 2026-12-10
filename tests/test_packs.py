"""Domain packs: validation, listing, install (sources + prerequisite seeds) and endpoints."""
import json

import pytest
from fastapi.testclient import TestClient

from knowledge_forge import learning, packs, web
from knowledge_forge.errors import NotFoundError, ValidationError

PACK = {"id": "tiny", "name": "Tiny", "description": "Two notes.", "style": "socratic",
        "sources": [{"type": "text", "title": "Chain rule note",
                     "text": "The chain rule gives the derivative of a composition of functions."},
                    {"type": "web", "url": "http://insecure.example/"}, {"type": "pdf", "url": "https://x/"}, "junk"],
        "prerequisites": [{"concept": "Backpropagation", "requires": ["Chain rule", "Backpropagation"]}]}


@pytest.fixture
def pack_dir(tmp_path, monkeypatch):
    d = tmp_path / "packs"
    d.mkdir()
    (d / "tiny.json").write_text(json.dumps(PACK), encoding="utf-8")
    (d / "broken.json").write_text("{", encoding="utf-8")
    monkeypatch.setenv("PACKS_DIR", str(d))
    return d


def test_validate_and_list(pack_dir):
    v = packs.validate_pack(PACK)
    assert [s["type"] for s in v["sources"]] == ["text"] and v["style"] == "socratic"
    with pytest.raises(ValidationError):
        packs.validate_pack({"id": "Bad Id", "sources": PACK["sources"]})
    with pytest.raises(ValidationError):
        packs.validate_pack({"id": "empty", "sources": []})
    assert [p["id"] for p in packs.list_packs()] == ["tiny"]
    with pytest.raises(NotFoundError):
        packs.load_pack("missing-pack")
    with pytest.raises(ValidationError):
        packs.load_pack("../etc")


def test_shipped_packs_are_valid(monkeypatch):
    monkeypatch.delenv("PACKS_DIR", raising=False)
    shipped = packs.list_packs()
    assert {p["id"] for p in shipped} >= {"ml-fundamentals", "upsc-polity", "paper-reading", "sample-neural-nets"}
    for p in shipped:
        assert p["sources"] > 0 and p["prerequisites"] > 0


def test_install_endpoint_ingests_and_seeds(pack_dir, kb, monkeypatch):
    monkeypatch.setattr(web, "ensure_model_configured", lambda: None)
    c = TestClient(web.create_app(kb))
    assert c.get("/api/packs").json()["packs"][0]["id"] == "tiny"
    r = c.post("/api/packs/install", json={"id": "tiny"}).json()
    assert r["success"] and r["added"] >= 1 and r["failed"] == 0 and r["seeded_edges"] == 1
    assert any(s["source"] == "Chain rule note" for s in kb.list_sources())
    assert learning.load_overrides()["add"] == [["backpropagation", "chain rule"]]
    assert c.post("/api/packs/install", json={"id": "nope-pack"}).status_code == 404
