"""One retry budget per provider call. Never replay a partially emitted answer."""
import random
import time
import httpx
from google import genai
from google.genai import types
from src.telemetry import span


def client(key):
    # Disable the SDK's nested retries so our attempt cap is meaningful.
    return genai.Client(api_key=key, http_options=types.HttpOptions(
        timeout=45000, retry_options=types.HttpRetryOptions(attempts=1)))


def retry(call, *, stream=False, **kwargs):
    for attempt in range(3):
        try:
            result = call(**kwargs)
            if not stream:
                return result
            # The SDK defers the HTTP request until the first iteration.
            from itertools import chain
            iterator = iter(result)
            first = next(iterator, None)
            return chain([first], iterator) if first is not None else iter(())
        except Exception as exc:
            code = getattr(exc, "code", None)
            if attempt == 2 or (code not in (408, 429, 500, 502, 503, 504)
                                and not isinstance(exc, httpx.TransportError)):
                raise
            delay = 2 ** attempt + random.uniform(0, 0.5)
            with span("gemini.retry", status=code, attempt=attempt+2, seconds=round(delay, 2)):
                time.sleep(delay)
