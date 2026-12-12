"""Offline tests for translation: retries, quota handling, pacing, reply parsing, input handling.

No network and no real sleeping: urllib and time.sleep are mocked. Synthetic data only.
"""
import io
import json
import os
import sys
import threading
import urllib.error

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import translate as t  # noqa: E402


def http_error(code, body="", headers=None):
    return urllib.error.HTTPError("http://x", code, "err", headers or {}, io.BytesIO(body.encode()))


GEMINI_PER_MINUTE = json.dumps({"error": {
    "code": 429, "status": "RESOURCE_EXHAUSTED",
    "message": "You exceeded your current quota, please check your plan and billing details.",
    "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "28s"}]}})

GEMINI_PER_DAY = json.dumps({"error": {
    "code": 429, "status": "RESOURCE_EXHAUSTED",
    "message": "You exceeded your current quota, please check your plan and billing details.",
    "details": [{"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                 "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}})


@pytest.fixture()
def fake(monkeypatch):
    """Replace sleeping and pacing; let each test script the sequence of provider replies."""
    class F:
        sleeps = []
        calls = 0
        script = []
    f = F()
    monkeypatch.setattr(t.time, "sleep", lambda s: f.sleeps.append(s))
    monkeypatch.setattr(t, "_wait_for_pace", lambda *a: None)

    def once(*a, **k):
        f.calls += 1
        step = f.script[min(f.calls - 1, len(f.script) - 1)]
        if isinstance(step, Exception):
            raise step
        return step
    monkeypatch.setattr(t, "_translate_once", once)
    return f


OK = ([{"id": 1, "text": "HI"}], {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})


def run():
    return t.translate_with_retry("gemini", "", "m", "key", "prompt")


def test_success_first_try(fake):
    fake.script = [OK]
    assert run() == OK and fake.calls == 1 and fake.sleeps == []


def test_per_minute_429_waits_for_server_delay_then_succeeds(fake):
    fake.script = [http_error(429, GEMINI_PER_MINUTE), OK]
    assert run() == OK
    assert fake.calls == 2
    assert 28 <= fake.sleeps[0] <= 28 * 1.2 + 0.01  # honoured the 28s retryDelay


def test_retry_after_header_wins(fake):
    fake.script = [http_error(429, "{}", {"Retry-After": "7"}), OK]
    run()
    assert 7 <= fake.sleeps[0] <= 7 * 1.2 + 0.01


def test_daily_quota_fails_fast(fake):
    fake.script = [http_error(429, GEMINI_PER_DAY)]
    with pytest.raises(RuntimeError, match="quota"):
        run()
    assert fake.calls == 1 and fake.sleeps == []


def test_openai_insufficient_quota_fails_fast(fake):
    fake.script = [http_error(429, '{"error": {"code": "insufficient_quota"}}')]
    with pytest.raises(RuntimeError, match="quota"):
        run()
    assert fake.calls == 1


@pytest.mark.parametrize("code", [401, 403])
def test_auth_errors_fail_fast(fake, code):
    fake.script = [http_error(code, "nope")]
    with pytest.raises(RuntimeError, match="Authentication"):
        run()
    assert fake.calls == 1


def test_wrong_model_name_fails_fast_with_a_clear_message(fake):
    body = ('{"error":{"code":404,"message":"models/foo is not found for API version v1beta, '
            'or is not supported for generateContent."}}')
    fake.script = [http_error(404, body)]
    with pytest.raises(RuntimeError, match="model name"):
        run()
    assert fake.calls == 1 and fake.sleeps == []  # not retried


def test_bad_request_fails_fast(fake):
    fake.script = [http_error(400, "bad")]
    with pytest.raises(RuntimeError, match="400"):
        run()
    assert fake.calls == 1


def test_503_backs_off_then_gives_up_after_three_retries(fake):
    fake.script = [http_error(503, "busy")]
    with pytest.raises(RuntimeError, match="unavailable"):
        run()
    assert fake.calls == 4 and len(fake.sleeps) == 3
    assert [round(s / b) for s, b in zip(fake.sleeps, (5, 15, 35))] == [1, 1, 1]


def test_network_error_is_retried(fake):
    fake.script = [urllib.error.URLError("down"), OK]
    assert run() == OK and fake.calls == 2


def test_pacing_spaces_requests_by_the_rpm_limit(monkeypatch):
    now = [1000.0]
    slept = []
    monkeypatch.setattr(t, "_t_now", lambda: now[0])
    monkeypatch.setattr(t, "_sleep", lambda s, cancel=None: (slept.append(s), now.__setitem__(0, now[0] + s)))
    t._last_request_time.clear()
    t._wait_for_pace("gemini", "u", 10)  # first call goes straight through
    t._wait_for_pace("gemini", "u", 10)  # second must wait 6 s
    assert slept == [pytest.approx(6.0)]
    t._wait_for_pace("gemini", "u", 0)   # 0 disables pacing
    assert slept == [pytest.approx(6.0)]


# ------------------------------------------------------------------ replies and inputs
def test_parse_reply_in_prose_and_code_fence():
    raw = 'Sure! Here you go:\n```json\n{"translations": [{"id": 1, "text": "HI"}]}\n```\nHope it helps.'
    assert t._parse_model_reply(raw)["translations"][0]["text"] == "HI"
    assert t._parse_model_reply('{"translations": []}') == {"translations": []}
    with pytest.raises(ValueError):
        t._parse_model_reply("no json here")


def test_normalise_context_accepts_both_shapes():
    got = t.normalise_context([["안녕", "HELLO"], {"src": "뭐?", "dst": "WHAT?"}, ["x"], "junk", ["", "EMPTY"]])
    assert got == [("안녕", "HELLO"), ("뭐?", "WHAT?")]


def test_normalise_blocks_drops_malformed_entries():
    got = t.normalise_blocks([{"id": "3", "text": "A"}, {"text": "no id"}, "junk", {"id": 4}])
    assert [(b["id"], b["text"]) for b in got] == [(3, "A"), (4, "")]


def test_prompt_contains_glossary_context_and_every_bubble():
    prompt = t._build_prompt([{"id": 1, "text": "안녕"}, {"id": 2, "text": "쾅"}],
                             [("뭐?", "WHAT?")], "민수 = MINSU", "ko", "en", "all_caps_comic")
    for needle in ("민수 = MINSU", "뭐? -> WHAT?", "id 1: 안녕", "id 2: 쾅", "all_caps_comic"):
        assert needle in prompt


def test_seam_dedupe_sends_a_shared_bubble_once():
    out, aliases = t.dedupe_seams([{"id": 1, "text": "A", "seam_key": "s"},
                                   {"id": 2, "text": "A", "seam_key": "s"}, {"id": 3, "text": "B"}])
    assert [b["id"] for b in out] == [1, 3]
    assert aliases == {2: 1}


def test_env_key_wins_over_stored_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "env-key")
    assert t._api_key_for({"translate_provider": "gemini", "translate_api_key": "stored"}) == ("env-key", True)
    monkeypatch.delenv("GEMINI_API_KEY")
    assert t._api_key_for({"translate_provider": "gemini", "translate_api_key": "stored"}) == ("stored", True)


# ------------------------------------------------------------------ the HTTP endpoints
import http.client  # noqa: E402

from http.server import ThreadingHTTPServer  # noqa: E402

from PIL import Image  # noqa: E402

from core import server as server_mod  # noqa: E402
from core.config import Block, Line  # noqa: E402


@pytest.fixture()
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(server_mod, "SETTINGS_PATH", str(tmp_path / "settings.json"), raising=False)
    import core.config as C
    monkeypatch.setattr(C, "SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setattr(C, "_app_settings", None)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server_mod.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()


def call(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def open_blank_page(port):
    buf = io.BytesIO()
    Image.new("RGB", (120, 90), (255, 255, 255)).save(buf, "PNG")
    status, body = call(port, "POST", "/api/open", buf.getvalue(), {"X-Filename": "p.png"})
    assert status == 200
    pid = json.loads(body)["id"]
    server_mod.PAGES[pid].blocks = [
        Block(id=i, box=(0, 10 * i, 50, 10 * i + 8), text="x", line_h=8.0,
              lines=[Line((0, 10 * i, 50, 10 * i + 8), "x", 0.9)]) for i in range(3)]
    return pid


def test_endpoint_reports_bubbles_the_model_skipped(server, monkeypatch):
    monkeypatch.setattr(server_mod, "translate_with_retry",
                        lambda *a, **k: ([{"id": 0, "text": "HI"}, {"id": 2, "text": "BYE"}], {}))
    pid = open_blank_page(server)
    body = json.dumps({"blocks": [{"id": i, "text": "한"} for i in range(3)]}).encode()
    status, data = call(server, "POST", f"/api/translate/{pid}", body, {"Content-Type": "application/json"})
    out = json.loads(data)
    assert status == 200 and out["missing"] == [1]
    assert out["translations"] == {"0": "HI", "2": "BYE"}


def test_endpoint_refuses_an_empty_page(server):
    pid = open_blank_page(server)
    status, _ = call(server, "POST", f"/api/translate/{pid}", b'{"blocks": []}',
                     {"Content-Type": "application/json"})
    assert status == 400


@pytest.mark.parametrize("path", ["/api/translate/test", "/api/translate/anything"])
def test_translate_endpoints_refuse_cross_site_requests(server, path):
    for headers in ({"Origin": "https://evil.example"}, {"Sec-Fetch-Site": "cross-site"},
                    {"Host": "evil.example"}):
        status, _ = call(server, "POST", path, b"{}", headers)
        assert status == 403, headers


def test_api_keys_are_never_sent_back(server):
    ok = {"Origin": f"http://127.0.0.1:{server}", "Content-Type": "application/json"}
    call(server, "POST", "/api/settings",
         json.dumps({"translate_api_key": "AIza-SECRET", "vlm_api_key": "sk-SECRET"}).encode(), ok)
    status, data = call(server, "GET", "/api/settings")
    assert status == 200 and b"SECRET" not in data
    assert json.loads(data)["settings"]["translate_api_key_set"] is True


# ------------------------------------------------------------------ Stop / cancellation
def test_cancel_wakes_a_retry_sleep_immediately(monkeypatch):
    import time as _time
    monkeypatch.setattr(t, "_last_request_time", {})
    calls = []

    def always_429(*a, **k):
        calls.append(1)
        raise urllib.error.HTTPError("u", 429, "x", {"Retry-After": "60"}, io.BytesIO(b"{}"))
    monkeypatch.setattr(t, "_translate_once", always_429)
    ev = threading.Event()
    threading.Timer(0.3, ev.set).start()
    t0 = _time.time()
    with pytest.raises(t.TranslateCancelled):
        t.translate_with_retry("openai", "u", "m", "k", "p", cancel=ev)
    assert _time.time() - t0 < 5 and len(calls) == 1  # woke from a 60 s wait, did not retry


def test_cancel_registry_signals_running_pages():
    ev = t.begin_translation("pg")
    assert t.cancel_translations("other") == 0 and not ev.is_set()
    assert t.cancel_translations() == 1 and ev.is_set()
    t.end_translation("pg", ev)
    assert t.cancel_translations() == 0


def test_endpoint_dedupes_seam_bubbles_and_copies_the_answer(server, monkeypatch):
    sent = []

    def fake(provider, base, model, key, prompt, **k):
        sent.append(prompt)
        return [{"id": 0, "text": "HELLO"}], {}
    monkeypatch.setattr(server_mod, "translate_with_retry", fake)
    pid = open_blank_page(server)
    body = json.dumps({"blocks": [{"id": 0, "text": "안녕", "seam_key": "s"},
                                  {"id": 1, "text": "안녕", "seam_key": "s"}]}).encode()
    status, data = call(server, "POST", f"/api/translate/{pid}", body, {"Content-Type": "application/json"})
    out = json.loads(data)
    assert status == 200 and out["translations"] == {"0": "HELLO", "1": "HELLO"} and out["missing"] == []
    assert "id 1:" not in sent[0]  # only one copy reached the model


def test_cancel_endpoint_and_stopped_translation(server, monkeypatch):
    def fake(*a, cancel=None, **k):
        server_mod.tmod.cancel_translations()   # Stop pressed mid-request
        return [{"id": 0, "text": "X"}], {}
    monkeypatch.setattr(server_mod, "translate_with_retry", fake)
    pid = open_blank_page(server)
    body = json.dumps({"blocks": [{"id": 0, "text": "한"}]}).encode()
    status, data = call(server, "POST", f"/api/translate/{pid}", body, {"Content-Type": "application/json"})
    assert status == 409  # the answer is discarded, not applied
    status, data = call(server, "POST", "/api/translate/cancel", b"{}")
    assert status == 200 and json.loads(data) == {"cancelled": 0}
