"""M05. Build, update and prune a disposable offline index.

Corpus and update sequence copied and trimmed from tests/test_paper_kb.py
(CORPUS and TestBuild.test_incremental_update_and_prune, 50e98d1).
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .cases import Case

_BASE = {"paper_id": "exo_base", "title": "Exogenous Variable Transformer",
         "abstract": "Known future inputs are exogenous variables."}
_GATED = {"paper_id": "exo_gated", "title": "Gated Weather Token Mixer",
          "abstract": "We propose a gated token mixer over weather tokens.", "cites": ["exo_base"]}
_LAGGED = {"paper_id": "exo_lagged", "title": "Shift Aware Decoder", "cites": ["exo_base"],
           "abstract": "A decoder estimates the time lag between irradiance forecasts and power."}
_UPDATED = dict(_GATED, title="Revised Token Mixer", abstract="A revised attention module.", cites=[])
_NEW = {"paper_id": "new_one", "title": "New", "abstract": "Brand new.", "cites": ["exo_base"]}
_TERMS = ("weather", "revised", "irradiance", "brand")


def _records(index):
    """Inspect persisted data, not counts returned by the builder."""
    from solarevo.paper_rag import PaperKB

    with closing(PaperKB(index)) as kb:
        papers = {}
        for paper_id in kb.ids():
            paper = kb.get(paper_id)
            papers[paper_id] = dict(title=paper.title, abstract=paper.abstract, terms=[])
        # Read the search index too. A stale FTS row can survive a metadata update.
        for term in _TERMS:
            for paper_id, _ in kb.search([term], 100):
                papers.setdefault(paper_id, {"terms": []})["terms"].append(term)
    # PaperKB.cites() filters dangling edges, so inspect the raw edge set as well.
    uri = (index / "papers.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        edges = set(db.execute("SELECT src, dst FROM citation_edges"))
    return papers, edges


def _compare(stage, wanted, papers, edges, previous=()):
    """Count each missing/extra paper or edge and each stale shared paper once."""
    metric = "index_mismatches"
    expected = {p["paper_id"]: p for p in wanted}
    expected_edges = {(p["paper_id"], ref) for p in wanted for ref in p.get("cites", [])}
    prior_ids = {p["paper_id"] for p in previous}
    prior_edges = {(p["paper_id"], ref) for p in previous for ref in p.get("cites", [])}
    for kind, target, observed, prior in (("paper", set(expected), set(papers), prior_ids),
                                          ("edge", expected_edges, edges, prior_edges)):
        # Keep a check for every deleted record, including successful removals.
        for key in sorted(target | observed | prior):
            label = key if kind == "paper" else "->".join(key)
            yield Case(metric, f"{stage}.{kind}.{label}", key in target, key in observed,
                       group={"difference": "missing" if key in target else "extra"})
    for key in sorted(expected.keys() & papers.keys()):
        content = {field: expected[key][field] for field in ("title", "abstract")}
        words = " ".join(content.values()).lower()
        content["terms"] = [term for term in _TERMS if term in words]
        yield Case(metric, f"{stage}.content.{key}", content, papers[key], group={"difference": "stale"})


def run(root: Path):
    from solarevo.paper_rag import build_kb

    index = root / "index"
    initial = [_BASE, _GATED, _LAGGED]
    previous = []
    # Incremental import omits two unchanged records. Only --prune should remove them.
    for stage, incoming, wanted in (
        ("build", initial, initial),
        ("update", [_UPDATED, _NEW], [_BASE, _UPDATED, _LAGGED, _NEW]),
        ("prune", [_BASE, _UPDATED], [_BASE, _UPDATED]),
    ):
        source = root / f"{stage}.jsonl"
        source.write_text("".join(json.dumps(p) + "\n" for p in incoming), encoding="utf-8")
        build_kb([source], index, prune=stage == "prune")
        yield from _compare(stage, wanted, *_records(index), previous=previous)
        previous = wanted
