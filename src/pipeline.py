"""Git-versioned model and prompt releases, with content-addressed cache identity."""
import hashlib
import json
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_min_length=1)


class Prompts(Frozen):
    answer: str
    stream: str
    judge: str
    comparison: str
    question: str
    stream_citation: str
    page_citation: str
    source: str


class Release(Frozen):
    id: str
    encoder: str
    generator: str
    fallback: str
    top_k: int = Field(ge=1, le=16)
    max_output_tokens: int = Field(gt=0)
    thinking_budget: int = Field(ge=0)
    prompts: Prompts


def load_release(name):
    if not re.fullmatch(r"v[1-9][0-9]*", name):
        raise ValueError("Invalid BITLENS_RELEASE")
    path = Path(__file__).with_name("releases") / (name + ".json")
    release = Release.model_validate_json(path.read_bytes())
    if release.id != name:
        raise ValueError("Release ID must match filename")
    return release


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def describe(release, settings, *, top_k, stream, compare, audit):
    mode = "stream" if stream or compare else "answer"
    params = dict(release=release.id, encoder=release.encoder, generator=settings.GEMINI_MODEL,
                  fallback=settings.VLM_MODEL_NAME, top_k=top_k, mode=mode,
                  compare=compare, audit=audit, collection=settings.QDRANT_COLLECTION)
    return {**params, "prompt_hash": fingerprint(release.prompts.model_dump()),
            "pipeline_id": fingerprint([release.model_dump(), params])}
