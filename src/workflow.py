"""Two-date visual comparison. Each branch receives only its authorized snapshot."""
from typing import TypedDict
from fastapi import HTTPException
from src import runtime
from src.telemetry import span
from src.versions import day, snapshot


def plan(store, allowed, body):
    when = day(body.as_of)
    with span("versions") as info:
        rows = runtime.documents(store, allowed)
        active, stamp = snapshot(store, allowed, when, rows)
        info.update(as_of=when, eligible=len(active))
        if not body.compare_to:
            return (active, None), stamp
        other = day(body.compare_to)
        if other == when:
            raise HTTPException(422, "Choose two different dates.")
        previous, old_stamp = snapshot(store, allowed, other, rows)
        if body.doc_id:
            doc = active.get(body.doc_id)
            active = {body.doc_id: doc} if doc else {}
            previous = {k: v for k, v in previous.items() if doc and
                        (v["department_id"], v["series_id"]) == (doc["department_id"], doc["series_id"])}
        info.update(compare_to=other, comparison_eligible=len(previous))
        return (active, previous), stamp + ":compare:" + old_stamp


class Evidence(TypedDict, total=False):
    primary: list
    comparison: list
    attempts: int


def search(retriever, query, body, dept, allowed, catalogs):
    current, other = catalogs

    def fetch(catalog, doc_id, k):
        return retriever.retrieve(query=query, top_k=k, doc_id=doc_id, department_id=dept,
                                  allowed_department_ids=allowed, catalog=catalog)

    with span("retrieval") as stats:
        if other is None:
            pages = fetch(current, body.doc_id, body.top_k)
        else:
            from langgraph.graph import StateGraph, START, END

            def branch(key, catalog, date):
                def run(state):
                    if state.get(key) or not catalog:
                        return {}
                    with span("retrieve." + key, date=date):
                        docs = fetch(catalog, next(iter(catalog)) if body.doc_id else None,
                                     min(16, body.top_k * (1 + state["attempts"])))
                        return {key: [dict(p, evidence_date=date) for p in docs if p["doc_id"] in catalog]}
                return run

            graph = StateGraph(Evidence)
            graph.add_node("first", branch("primary", current, day(body.as_of)))
            graph.add_node("second", branch("comparison", other, day(body.compare_to)))
            graph.add_node("verify", lambda s: {"attempts": s["attempts"] + 1})
            graph.add_node("retry", lambda s: {"attempts": s["attempts"]})
            for node in ("first", "second"):
                graph.add_edge(START, node)
                graph.add_edge("retry", node)
            graph.add_edge(["first", "second"], "verify")

            def route(s):
                complete = s.get("primary") and s.get("comparison")
                return END if complete or s["attempts"] >= 2 or not current or not other else "retry"

            graph.add_conditional_edges("verify", route)
            result = graph.compile().invoke({"attempts": 0})
            stats["attempts"] = result["attempts"]
            pages = (result["primary"] + result["comparison"]
                     if result.get("primary") and result.get("comparison") else [])
        stats["sources"] = [f"{p.get('doc_id')}:{p.get('page_num')}" for p in pages]
        return pages


def prompt(query, body):
    if not body.compare_to:
        return query
    from langchain_core.prompts import PromptTemplate
    template = PromptTemplate.from_template(
        "Compare evidence as of {primary} with {comparison}. Cite both dates separately. "
        "State when evidence is insufficient. Question: {question}")
    return template.format(primary=day(body.as_of), comparison=day(body.compare_to), question=query)
