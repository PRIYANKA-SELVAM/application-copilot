"""The language model behind the agents: Google Gemini over plain HTTPS (free tier).

Every agent calls `model.run(task, system, prompt, data)`. The Gemini model uses the
prompts; the offline model (copilot/offline.py) uses the structured `data` instead, so
the whole graph can run, be tested and be evaluated without an API key.
"""

import json
import re
import threading
import time
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .config import MODEL
from .resume import scrub_pii


class ModelError(Exception):
    """The model call failed or returned something unusable."""


def parse_json(text):
    """Parse a JSON object from model output, tolerating ```json fences and chatter."""
    text = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ModelError("The model did not return a JSON object")
    try:
        value = json.loads(text[start:end + 1])
    except ValueError:
        raise ModelError("The model returned invalid JSON") from None
    if not isinstance(value, dict):
        raise ModelError("The model did not return a JSON object")
    return value


def gemini_request(api_key, payload, model=MODEL, *, sleep=time.sleep):
    """POST to Gemini with retries on rate limits and server errors. Returns the parsed JSON."""
    body = json.dumps(payload).encode()
    for attempt in range(5):
        request = Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        request.add_unredirected_header("x-goog-api-key", api_key)
        try:
            with urlopen(request, timeout=90) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code in (429, 500, 503) and attempt < 4:
                sleep(10 * (attempt + 1))
                continue
            detail = ""
            try:
                info = json.load(error).get("error", {})
                detail = f" ({info.get('status', '')}: {str(info.get('message', ''))[:160]})"
            except (ValueError, AttributeError):
                pass
            raise ModelError(f"Gemini returned HTTP {error.code}{detail}".replace(api_key, "***")) from None
        except (HTTPException, OSError):
            if attempt < 4:
                sleep(3)
                continue
            raise ModelError("The Gemini request failed or timed out") from None
        except ValueError:
            raise ModelError("Gemini returned an unreadable response") from None
    raise ModelError("The Gemini request failed")


def response_text(result):
    candidates = (result or {}).get("candidates") or []
    if not candidates:
        reason = (result or {}).get("promptFeedback", {}).get("blockReason", "no candidates")
        raise ModelError(f"Gemini returned no answer ({reason})")
    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text.strip():
        raise ModelError("Gemini returned an empty answer")
    return text


class GeminiModel:
    offline = False

    def __init__(self, api_key, model=MODEL, *, request=gemini_request, min_interval=0.0, clock=time.monotonic,
                 sleep=time.sleep):
        if not api_key:
            raise ModelError("GEMINI_API_KEY is not set")
        self.api_key, self.name, self.request = api_key, model, request
        self.min_interval, self.clock, self.sleep = min_interval, clock, sleep
        self.calls = 0
        self._last = None
        self._lock = threading.Lock()  # the team runs roles in parallel; keep requests paced

    def _pace(self):
        with self._lock:
            if self.min_interval and self._last is not None:
                wait = self.min_interval - (self.clock() - self._last)
                if wait > 0:
                    self.sleep(wait)
            self._last = self.clock()
            self.calls += 1

    def run(self, task, system, prompt, data=None, *, json_mode=True, temperature=0.2):
        # Privacy gate at the network boundary: no phone numbers, emails, street addresses
        # or non-public links ever leave the machine, whatever the caller put in the prompt.
        system, prompt = scrub_pii(system), scrub_pii(prompt)
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        if json_mode:
            payload["generationConfig"]["responseMimeType"] = "application/json"
        last_error = None
        for _ in range(2):  # one retry if the JSON is unusable
            self._pace()
            text = response_text(self.request(self.api_key, payload, self.name))
            if not json_mode:
                return text.strip()
            try:
                return parse_json(text)
            except ModelError as error:
                last_error = error
        raise last_error
