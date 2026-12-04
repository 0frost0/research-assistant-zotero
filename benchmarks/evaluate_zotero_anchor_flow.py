"""Replay the frozen Zotero development set through the real text QA workflow.

Use a disposable copy of the knowledge DB and a separate profile root. Outputs
contain anchor ranks and counts only. Each requested case runs real inference.
"""
import argparse
import asyncio
from collections import Counter
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv
from benchmarks.build_qwen_stage1_zotero_set import construct
from benchmarks.evaluate_qwen_stage1 import classify_retrieval_warning, ranks
from research_assistant.core.service_context import stored_service_context
from research_assistant.knowledge.qa import EvidenceQA, normalized
from research_assistant.knowledge.service import KnowledgeService, zotero_url
from research_assistant.knowledge.store import KnowledgeStore
from research_assistant.retrieval.query_intent import definition_query


class ObservedSearch(KnowledgeService):
    def search(self, data, **kwargs):
        result = super().search(data, **kwargs)
        warning = classify_retrieval_warning(result.get("warning"))["class"]
        self.searches.append({"backend": result["backend"], "warning": warning})
        return result


def summarize_answer(answer, expected, rounds):
    trace = answer["trace"]
    steps = [s for s in trace["steps"] if s["stage"] == "retrieve"]
    if len(steps) != len(rounds):
        raise ValueError("Missing selection observation")
    hint = definition_query(answer["question"])
    for record, step in zip(rounds, steps):
        record.update(candidates=step["candidates"], selected=step["selected"],
                      rerank=step["rerank"]["status"], rerank_reused=step["rerank"].get("reused", False),
                      rerank_ms=step["rerank"]["elapsed_ms"], rotated=step["rotated"],
                      definition_hint_used=any(s["query"] == hint for s in step["searches"]))
    citations = [c for claim in answer["claims"] for c in claim["citations"]]
    excerpts = [dict(c, quote=c["support_quote"]) for c in citations]
    return {"status": answer["status"], "rounds": rounds,
            "returned_review_round": trace.get("returned_review_round"),
            "review_verdict_counts": [{k: call[k] for k in ("off_topic_verdicts", "unsupported_verdicts") if k in call}
                                      for call in trace.get("calls", []) if call["role"] == "review" and call["status"] == "succeeded"],
            "review": [{k: s.get(k) for k in ("round", "draft_claims", "grounded_claims", "accepted", "question_relevant")}
                       for s in trace["steps"] if s["stage"] == "answer_review"],
            "cited_passage_ranks": ranks(citations, expected), "cited_excerpt_ranks": ranks(excerpts, expected),
            "citations": len(citations), "claims": len(answer["claims"]), "gaps": len(answer["gaps"]),
            "elapsed_ms": trace["elapsed_ms"], "model_calls": trace["model_calls"],
            "backend": trace.get("retrieval_backend"), "error": trace.get("error_type"),
            "warning_count": len(answer["warnings"])}


def summarize_cases(rows):
    positives = [r for r in rows if r["scored"]]
    complete = [r for r in positives if r["status"] in ("answered", "partial", "no_evidence")]
    counts = Counter()
    for row in complete:
        for i in range(row["anchors"]):
            if any(s["pool_ranks"][i] is not None for s in row["rounds"]):
                counts["in_pool"] += 1
            if any(s["selected_ranks"][i] is not None for s in row["rounds"]):
                counts["selected"] += 1
            if row["cited_passage_ranks"][i] is not None:
                counts["in_cited_passage"] += 1
            if row["cited_excerpt_ranks"][i] is not None:
                counts["in_cited_excerpt"] += 1
    return {"positive_cases": len(positives), "completed_positive_cases": len(complete),
            "positive_statuses": dict(Counter(r["status"] for r in positives)),
            "anchors_in_completed_cases": sum(r["anchors"] for r in complete),
            "anchor_counts": {k: counts[k] for k in ("in_pool", "selected", "in_cited_passage", "in_cited_excerpt")},
            "unscored_cases": len(rows) - len(positives)}


def check_citations(answer, snapshot, store):
    if answer["revisions"] != {b["id"]: b["revision"] for b in snapshot["bases"]}:
        raise ValueError("Knowledge base revision changed")
    entities = {e["id"]: e for e in snapshot["entities"] if e["data"]["kind"] == "document"}
    matched = 0
    with store.transaction() as con:
        for claim in answer["claims"]:
            for cite in claim["citations"]:
                entity = entities[cite["entity_id"]]
                source = entity["data"]["hash"]
                page = cite["page"]
                if (cite["source_id"] != source + ".pdf" or cite["revision"] != entity["revision"]
                        or cite["url"] != zotero_url(entity["library"], entity["data"]["key"], page)):
                    raise ValueError("Citation source, revision or Zotero link mismatch")
                raw = con.execute("SELECT pages FROM objects WHERE hash=?", (source,)).fetchone()[0]
                excerpt = normalized(cite["support_quote"])
                matched += bool(excerpt) and any(p["page"] == page and excerpt in normalized(p["text"])
                                                 for p in json.loads(raw))
    return matched


async def run(args):
    root, profile = args.root.resolve(), args.profile_root.resolve()
    if root == profile or not (root / ".data/zotero/knowledge.sqlite3").is_file():
        raise ValueError("Provide a separate, existing knowledge snapshot")
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.getenv("RESEARCH_RERANKER_URL"):
        raise ValueError("Set RESEARCH_RERANKER_URL to the configured reranking endpoint")
    raw = args.dataset.read_bytes()
    dataset = json.loads(raw)
    rebuilt = construct(root)
    if (dataset["split"] != "development" or dataset["snapshot"] != rebuilt["snapshot"]
            or dataset["cases"] != rebuilt["cases"]):
        raise ValueError("Frozen cases, anchors or library snapshot changed")
    cases = {c["id"]: c for c in dataset["cases"]}
    ids = args.case_ids if args.case_ids is not None else list(cases)
    if len(ids) != len(set(ids)) or set(ids) - cases.keys():
        raise ValueError("Unknown or duplicate case ID")
    selected = [cases[i] for i in ids]
    if args.probe:
        selected.insert(0, dict(id="user-probe", query=args.probe, expected=[], scored=False,
                                kb_ids=[dataset["snapshot"]["kb_id"]]))
    engine_source = Path(inspect.getfile(EvidenceQA)).read_text("utf-8").encode("utf-8")
    report = {"dataset_sha256": hashlib.sha256(raw).hexdigest(), "split": "development",
              "qa_source_sha256": hashlib.sha256(engine_source).hexdigest(),
              "membership_manifest_sha256": dataset["snapshot"]["membership_manifest_sha256"],
              "requested": [c["id"] for c in selected], "cases": [], "complete": False}
    store = KnowledgeStore(root)
    snap = store.snapshot([dataset["snapshot"]["kb_id"]])
    service = ObservedSearch(store, "multimodal")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out)
    with stored_service_context(profile, snap["bases"][0]["connection"]):
        for case in selected:
            expected, rounds = case["expected"], []
            service.searches = []

            def observe(pool, ranked, evidence):
                rounds.append({"pool_ranks": ranks(pool, expected), "reranked_ranks": ranks(ranked, expected),
                               "selected_ranks": ranks(evidence, expected)})

            qa = EvidenceQA(service, observe_selection=observe)
            # Only the question and scope enter the model/retrieval pipeline.
            answer = await qa.ask({"kb_ids": case["kb_ids"], "query": case["query"]})
            report["model"] = answer["trace"]["model"]
            report["review_model"] = answer["trace"]["review_model"]
            row = summarize_answer(answer, expected, rounds)
            row["page_matched_citations"] = check_citations(answer, snap, store)
            row.update(id=case["id"], scored=case.get("scored", True), anchors=len(expected),
                       searches=service.searches)
            report["cases"].append(row)
            degraded = any(r["rerank"] not in ("succeeded", "no_eligible_passages") for r in rounds) or any(
                s["backend"] != "multimodal-hybrid" or s["warning"] not in ("none", "coverage")
                for s in service.searches)
            report["complete"] = len(report["cases"]) == len(selected) and not degraded
            report["summary"] = summarize_cases(report["cases"])
            tmp = args.output.with_suffix(args.output.suffix + ".tmp")
            tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
            tmp.replace(args.output)
            print(case["id"], row["status"], row["model_calls"], flush=True)
            if degraded:
                raise RuntimeError("Retrieval or reranking degraded; inspect the partial receipt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile-root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case-ids", nargs="+")
    parser.add_argument("--probe", help="An extra unscored user question in the same knowledge base")
    args = parser.parse_args()
    load_dotenv(args.profile_root / ".env")
    asyncio.run(run(args))
