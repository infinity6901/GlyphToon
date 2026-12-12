"""GlyphToon core translate — Gemini + OpenAI-compatible text translation (Phase 1).

Text-only translation by default: sends structured OCR JSON (not page images).
Supports gemini (default) and openai_compat (Ollama / LM Studio / any OpenAI-style
server). All network calls use urllib.request. Every endpoint is guarded by
_is_local_request(mutating=True).
"""
import json
import os
import random
import threading
import time
import urllib.request
import urllib.error

from .config import (
    load_app_settings, DEFAULT_APP_SETTINGS,
)

# ----------------------------------------------------------------------------
# Translation state (per-app, in memory)
# ----------------------------------------------------------------------------

_translate_lock = threading.RLock()
# page_id -> {block_id: sfx_cat} (Phase 3: translation LLM SFX tags)
_page_sfx_tags = {}
# page_id -> {"translated": bool, "translations": {block_id: text}, "updated_at": float}
_page_translation_state = {}
# Last request time per provider+base_url for RPM pacing
_last_request_time = {}


def _t_now():
    return time.time()


def _tell_translated(pid):
    with _translate_lock:
        st = _page_translation_state.get(pid)
        if st is None:
            st = {"translated": False, "translations": {}, "updated_at": 0.0}
            _page_translation_state[pid] = st
        st["translated"] = True
        st["updated_at"] = _t_now()


def _is_page_translated(pid):
    with _translate_lock:
        st = _page_translation_state.get(pid)
        return bool(st and st.get("translated"))


def _get_page_translations(pid):
    with _translate_lock:
        st = _page_translation_state.get(pid)
        if st is None:
            return {}
        return dict(st.get("translations", {}))


def _set_page_translations(pid, translations):
    with _translate_lock:
        st = _page_translation_state.get(pid)
        if st is None:
            st = {"translated": False, "translations": {}, "updated_at": 0.0}
            _page_translation_state[pid] = st
        st["translations"] = dict(translations or {})
        st["updated_at"] = _t_now()


def _clear_page_translation(pid):
    with _translate_lock:
        _page_translation_state.pop(pid, None)
        _page_sfx_tags.pop(pid, None)


# ----------------------------------------------------------------------------
# SFX tags from translation replies (Phase 3)
# ----------------------------------------------------------------------------

def set_sfx_tags(pid, tags):
    """Store {block_id: sfx_cat} for a page."""
    with _translate_lock:
        _page_sfx_tags[pid] = dict(tags or {})


def get_sfx_tags(pid):
    with _translate_lock:
        return dict(_page_sfx_tags.get(pid) or {})


# ----------------------------------------------------------------------------
# Settings helpers (translation keys)
# ----------------------------------------------------------------------------

TRANSLATE_KEYS = {
    "translate_provider", "translate_base_url", "translate_model",
    "translate_api_key", "translate_source_lang", "translate_target_lang",
    "translate_style", "translate_glossary", "translate_context_lines",
    "translate_rpm_limit",
}


def translate_settings(cfg=None):
    cfg = cfg or load_app_settings()
    return {k: cfg.get(k, DEFAULT_APP_SETTINGS.get(k)) for k in sorted(TRANSLATE_KEYS)}


def _api_key_for(cfg):
    """Resolve the effective API key: env var wins, then stored key."""
    provider = (cfg.get("translate_provider") or "gemini").lower()
    env_var = "GEMINI_API_KEY" if provider == "gemini" else "GLYPHT_TRANSLATE_API_KEY"
    env_key = (os.environ.get(env_var) or "").strip()
    if env_key:
        return env_key, True
    stored = (cfg.get("translate_api_key") or "").strip()
    return stored, bool(stored)


# ----------------------------------------------------------------------------
# Prompt building
# ----------------------------------------------------------------------------

_SYSTEM_INSTRUCTION = (
    "You are a comic localisation assistant. Translate Korean manhwa speech-bubble "
    "text into natural, short English suitable for comic lettering. Keep bubble-length "
    "phrasing, preserve tone and onomatopoeia, and output STRICT JSON only. Do not "
    "add explanations. Each bubble is numbered by id; translate enabled bubbles and "
    "return one entry per id. The sfx_cat field is optional: classify sound effects as "
    "dialogue | impact | slash | motion | soft | mech | horror when obvious, "
    "otherwise omit it."
)


def _build_prompt(blocks, prev_context, glossary, source_lang, target_lang, style):
    """Build the translation prompt. blocks: list of {id, text} (enabled, de-duped seams)."""
    lines = []
    lines.append(f"Translate from {source_lang} to {target_lang}. Style: {style}.")
    if glossary:
        lines.append("Glossary (Korean = English):")
        for gline in glossary.split("\n"):
            gline = gline.strip()
            if gline:
                lines.append("  - " + gline)
    if prev_context:
        lines.append("Recent context (KO -> EN) from the previous page:")
        for ko, en in prev_context:
            lines.append(f"  {ko} -> {en}")
    lines.append("Bubbles (translate each, keep the id):")
    for b in blocks:
        lines.append(f"  id {b['id']}: {b['text']}")
    lines.append('Output: {"translations": [{"id": <number>, "text": "<English>", "sfx_cat": "<optional>"}]}')
    return "\n".join(lines)


def normalise_blocks(blocks):
    """Keep only well-formed {id, text, ...} entries from the page's block list."""
    out = []
    for b in blocks or []:
        if not isinstance(b, dict):
            continue
        try:
            bid = int(b["id"])
        except Exception:
            continue
        out.append(dict(b, id=bid, text=str(b.get("text", ""))))
    return out


def normalise_context(ctx, limit=12):
    """Accept [[ko, en], ...] or [{src, dst}, ...] and return [(ko, en), ...]."""
    pairs = []
    for item in ctx or []:
        try:
            if isinstance(item, dict):
                ko, en = item.get("src", item.get("ko", "")), item.get("dst", item.get("en", ""))
            elif isinstance(item, (list, tuple)):
                ko, en = item[0], item[1]
            else:
                continue
            if str(ko).strip() and str(en).strip():
                pairs.append((str(ko), str(en)))
        except Exception:
            continue
    return pairs[-limit:]


def _seam_dedupe(blocks):
    """De-duplicate seam-stitched bubbles: a bubble shared across a page boundary is
    sent once (the page that owns it). Returns the list to send."""
    seen_keys = set()
    out = []
    for b in blocks:
        key = b.get("seam_key") or b["id"]
        if key in seen_keys:
            continue
        seen_keys.add(key)
        out.append({"id": b["id"], "text": b.get("text", "")})
    return out


# ----------------------------------------------------------------------------
# HTTP request helper (reuses the OpenAI-compatible pattern already in the app)
# ----------------------------------------------------------------------------

def _chat_completions(base_url, model, messages, api_key, timeout=120, response_format=None):
    """POST to an OpenAI-compatible /chat/completions endpoint. Returns parsed JSON."""
    base = (base_url or "http://127.0.0.1:11434/v1").rstrip("/")
    payload = {"model": model, "messages": messages, "temperature": 0.0}
    if response_format:
        payload["response_format"] = response_format
    headers = {"Content-Type": "application/json", "User-Agent": "GlyphToon/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    return json.loads(body)


def _gemini_translate(model, api_key, prompt, timeout=120):
    """Call Gemini generateContent with systemInstruction and JSON response mime type."""
    base = "https://generativelanguage.googleapis.com/v1beta"
    url = f"{base}/models/{model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": _SYSTEM_INSTRUCTION}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "translations": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "id": {"type": "INTEGER"},
                                "text": {"type": "STRING"},
                                "sfx_cat": {"type": "STRING"},
                            },
                            "required": ["id", "text"],
                        },
                    }
                },
                "required": ["translations"],
            },
        },
    }
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    data = json.loads(body)
    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    text = "".join(p["text"] for p in parts if "text" in p)
    parsed = json.loads(text)
    if isinstance(parsed, dict) and "usageMetadata" in data:
        parsed["usageMetadata"] = data["usageMetadata"]
    return parsed


def _parse_model_reply(raw_text):
    """Parse a model reply that should be JSON. Handles replies wrapped in prose or
    code fences. Returns the parsed object or raises ValueError."""
    text = raw_text.strip()
    # Strip code fences
    if text.startswith("```"):
        text = text.split("```", 2)
        if len(text) >= 3:
            text = text[1]
            # drop optional language tag line
            if text.lstrip().startswith("{"):
                pass
            else:
                first = text.find("{")
                last = text.rfind("}")
                if first >= 0 and last > first:
                    text = text[first:last + 1]
    # Find the first { ... } block
    first = text.find("{")
    last = text.rfind("}")
    if first >= 0 and last > first:
        text = text[first:last + 1]
    return json.loads(text)


# ----------------------------------------------------------------------------
# Pacing / retry
# ----------------------------------------------------------------------------

_BACKOFF_SECONDS = [5, 15, 35]


def _pace_key(provider, base_url):
    return f"{provider}|{base_url}"


def _wait_for_pace(provider, base_url, rpm_limit):
    """Ensure minimum spacing between requests for the same provider+base_url.
    The next free slot is reserved under the lock, so two threads can never fire together."""
    if not rpm_limit or rpm_limit <= 0:
        return
    min_gap = 60.0 / float(rpm_limit)
    key = _pace_key(provider, base_url)
    with _translate_lock:
        now = _t_now()
        slot = max(now, _last_request_time.get(key, 0.0) + min_gap)
        _last_request_time[key] = slot
    delay = slot - now
    if delay > 0:
        time.sleep(delay)


def _translate_once(provider, base_url, model, api_key, prompt, timeout=120):
    """One translation request. Returns (translations_list, usage_dict) or raises."""
    provider = (provider or "gemini").lower()
    if provider == "gemini":
        data = _gemini_translate(model, api_key, prompt, timeout=timeout)
        translations = data.get("translations", [])
        usage = data.get("usageMetadata", {}) or {}
        return translations, {"input_tokens": usage.get("promptTokenCount", 0),
                              "output_tokens": usage.get("candidatesTokenCount", 0),
                              "total_tokens": usage.get("totalTokenCount", 0)}
    else:
        # OpenAI-compatible (Ollama, LM Studio, etc.)
        messages = [
            {"role": "system", "content": _SYSTEM_INSTRUCTION},
            {"role": "user", "content": prompt},
        ]
        rf = {"type": "json_object"}
        data = _chat_completions(base_url, model, messages, api_key,
                                 timeout=timeout, response_format=rf)
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        parsed = _parse_model_reply(content)
        translations = parsed.get("translations", [])
        usage = data.get("usage", {}) or {}
        return translations, {"input_tokens": usage.get("prompt_tokens", 0),
                              "output_tokens": usage.get("completion_tokens", 0),
                              "total_tokens": usage.get("total_tokens", 0)}


_MAX_WAIT = 90.0


def _retry_delay_from_body(body):
    """Gemini puts the wait time in the error body (RetryInfo.retryDelay, e.g. "28s")."""
    try:
        info = json.loads(body).get("error", {})
        for d in info.get("details", []) or []:
            rd = d.get("retryDelay")
            if rd:
                return float(str(rd).rstrip("s"))
    except Exception:
        pass
    return None


def _is_daily_quota(body):
    """True only when the *daily* (or billing) quota is used up, which waiting won't fix.
    A per-minute limit also says "exceeded your current quota", so look at the quota id."""
    low = (body or "").lower()
    if "insufficient_quota" in low:  # OpenAI-style: out of credit
        return True
    try:
        info = json.loads(body).get("error", {})
        for d in info.get("details", []) or []:
            for v in d.get("violations", []) or []:
                qid = str(v.get("quotaId", "")) + " " + str(v.get("quotaMetric", ""))
                if "perday" in qid.lower().replace("_", "").replace(" ", "") or "per day" in qid.lower():
                    return True
    except Exception:
        pass
    return "per day" in low or "perday" in low.replace("_", "").replace(" ", "")


def _http_error_message(code, body):
    snippet = (body or "")[:200]
    if code == 404:
        return f"Model or endpoint not found (404). Check the model name in Settings > Translate. {snippet}"
    if code == 400:
        return f"The provider rejected the request (400). {snippet}"
    return f"Translation request failed ({code}): {snippet}"


def translate_with_retry(provider, base_url, model, api_key, prompt, timeout=120):
    """Translate with pacing and retries.

    Retried: 429 per-minute limits (waits the server's Retry-After / retryDelay), 500/502/503/504,
    and network errors. Fails at once: 401/403 (bad key), exhausted daily quota or credit, and any
    other 4xx such as a wrong model name (retrying cannot fix those)."""
    rpm = 10
    try:
        raw_rpm = load_app_settings().get("translate_rpm_limit", 10)
        rpm = 10 if raw_rpm is None else int(raw_rpm)
    except Exception:
        rpm = 10
    last_error = None
    for attempt in range(4):  # 1 initial + 3 retries
        _wait_for_pace(provider, base_url, rpm)
        try:
            return _translate_once(provider, base_url, model, api_key, prompt, timeout=timeout)
        except urllib.error.HTTPError as e:
            code = e.code
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            if code in (401, 403):
                raise RuntimeError(f"Authentication failed ({code}). Check your API key and provider.")
            if code == 429 and _is_daily_quota(body):
                raise RuntimeError(f"API quota exhausted ({code}): {body[:200]}")
            if code == 429 or code in (500, 502, 503, 504):
                what = "Rate limited" if code == 429 else "Provider unavailable"
                if attempt >= 3:
                    raise RuntimeError(f"{what} ({code}) after {attempt + 1} attempts: {body[:200]}")
                wait = None
                try:
                    ra = e.headers.get("Retry-After") if e.headers else None
                    if ra:
                        wait = float(ra)
                except Exception:
                    wait = None
                if wait is None:
                    wait = _retry_delay_from_body(body)
                if wait is None:
                    wait = _BACKOFF_SECONDS[min(attempt, 2)]
                time.sleep(min(wait, _MAX_WAIT) * random.uniform(1.0, 1.2))
                last_error = RuntimeError(f"{what} ({code}): {body[:200]}")
                continue
            raise RuntimeError(_http_error_message(code, body))
        except Exception as e:
            last_error = e
            if attempt >= 3:
                break
            wait = _BACKOFF_SECONDS[min(attempt, 2)]
            time.sleep(wait * random.uniform(0.8, 1.2))
    raise last_error or RuntimeError("Translation failed")


# ----------------------------------------------------------------------------
# Public API used by the server
# ----------------------------------------------------------------------------

def build_translation_context(page, blocks, cfg):
    """Assemble the payload for /api/translate/<pid>.
    blocks: list of block dicts from the UI (with id, text, enabled, seam_key).
    Returns {blocks_to_send, prev_context, glossary}.
    """
    enabled = [b for b in blocks if b.get("enabled") and str(b.get("text", "")).strip()]
    to_send = _seam_dedupe(enabled)
    prev_context = []
    glossary = (cfg.get("translate_glossary") or "").strip()
    return {"blocks": to_send, "prev_context": prev_context, "glossary": glossary}


def apply_translations(page_id, translations):
    """Store translations for a page and mark it translated."""
    with _translate_lock:
        _set_page_translations(page_id, translations)
        _tell_translated(page_id)


def get_translation_status(page_id):
    return {"translated": _is_page_translated(page_id)}


def test_connection(provider, base_url, model, api_key, timeout=30):
    """Test connection to the translation provider. Returns {ok, model, latency_ms} or {error}."""
    provider = (provider or "gemini").lower()
    t0 = _t_now()
    try:
        if provider == "gemini":
            # Minimal call: ask for a single token JSON
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            payload = {
                "contents": [{"role": "user", "parts": [{"text": 'Reply with JSON: {"ok":true}'}] }],
                "generationConfig": {"responseMimeType": "application/json"},
            }
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key}, method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp.read()
        else:
            messages = [{"role": "user", "content": 'Reply with JSON: {"ok":true}'}]
            _chat_completions(base_url, model, messages, api_key, timeout=timeout,
                              response_format={"type": "json_object"})
        return {"ok": True, "model": model, "latency_ms": int((_t_now() - t0) * 1000)}
    except Exception as e:
        return {"ok": False, "error": str(e)}
