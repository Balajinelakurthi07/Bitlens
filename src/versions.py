"""Effective dates are UTC calendar days. Only published revisions enter a snapshot."""
from datetime import date, datetime, timezone
from itertools import groupby
import hashlib
import json


def day(value: date | None = None) -> str:
    return (value or datetime.now(timezone.utc).date()).isoformat()


def timeline(records, when):
    # An undated legacy PDF is its own family with an unknown lower bound.
    docs = [dict(r, series_id=r.get("series_id") or r["doc_id"],
                 valid_from=r.get("valid_from")) for r in records]

    def family(d):
        return d["department_id"], d["series_id"]

    docs.sort(key=lambda d: (*family(d), d["valid_from"] or ""))
    for _, group in groupby(docs, family):
        revisions = list(group)
        for index, item in enumerate(revisions):
            start = item["valid_from"]
            end = revisions[index+1]["valid_from"] if index+1 < len(revisions) else None
            if index+1 < len(revisions) and start == end:
                raise ValueError("Conflicting revision dates in index")
            item.update(valid_to=end, effective=(not start or start <= when) and (not end or when < end))
    return docs


def snapshot(store, allowed, when, rows=None):
    revisions = timeline(rows if rows is not None else store.list_documents(allowed_department_ids=allowed), when)
    active = {d["doc_id"]: d for d in revisions if d["effective"]}
    # Future scheduling and backfills can change interval metadata even for old answers.
    fingerprint = hashlib.sha256(json.dumps(active, sort_keys=True).encode()).hexdigest()
    return active, when + ":" + fingerprint
