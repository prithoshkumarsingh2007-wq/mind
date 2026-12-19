"""Comprehensive tests for MindCare: Gemini Free API, permanent language lock, 10-class emotion, safety & UI."""

from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
import pytest

import ai
import database
import main
import safety


def _make_gemini_response(text: str) -> SimpleNamespace:
    return SimpleNamespace(text=text)


def _make_async_pager(models: list[SimpleNamespace]):
    class _Pager:
        def __init__(self, items):
            self._items = items
            self._idx = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._idx >= len(self._items):
                raise StopAsyncIteration
            item = self._items[self._idx]
            self._idx += 1
            return item

    return _Pager(models)


def _content_texts(contents) -> list[str]:
    if isinstance(contents, str):
        return [contents]
    texts: list[str] = []
    for item in contents:
        for part in getattr(item, "parts", []) or []:
            txt = getattr(part, "text", None)
            if txt:
                texts.append(txt)
    return texts


@pytest.fixture()
def isolated_client(tmp_path, monkeypatch):
    """Provide a TestClient backed by a fresh temporary SQLite DB and isolated from local .env."""
    db_file = tmp_path / "test_mindcare.db"
    monkeypatch.setenv("DATABASE_PATH", str(db_file))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(main, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setattr(ai, "load_backend_env", lambda *args, **kwargs: None)
    ai._VERIFIED_MODEL_CACHE.clear()
    database.init_db()
    with TestClient(main.app) as client:
        yield client


def test_missing_api_key_returns_honest_503_not_fake_reply(isolated_client):
    status = isolated_client.get("/api/status").json()
    assert status["ai_configured"] is False
    assert status["provider"] == "gemini-free"

    res = isolated_client.post("/chat", json={"message": "Hello, I feel stressed."})
    assert res.status_code == 503
    assert res.json()["code"] == "AI_NOT_CONFIGURED"
    assert "GEMINI_API_KEY" in res.json()["detail"]
    assert isolated_client.get("/history").json()["conversations"] == []


@pytest.mark.parametrize(
    ("first_msg", "expected_lang", "followup_msg"),
    [
        ("Hiii da, enaku romba stress ah iruku.", "Tanglish", "I don't know what to do."),
        ("Hello, my name is Sai.", "English", "Enaku romba stress ah iruku."),
        ("வணக்கம், என் பெயர் சாய்.", "Tamil", "I am feeling stressed today."),
        ("मुझे बहुत तनाव हो रहा है।", "Hindi", "I don't know what to do."),
        ("Mujhe bahut tension hai.", "Romanized Hindi", "I don't know what to do."),
        ("నాకు చాలా బాధగా ఉంది.", "Telugu", "I feel tired today."),
        ("എനിക്ക് വളരെ വിഷമമാണ്.", "Malayalam", "What should I do?"),
        ("Estoy muy triste.", "Spanish", "I feel overwhelmed."),
        ("أشعر بقلق شديد وحزن", "Arabic", "Please help me."),
    ],
)
def test_permanent_language_lock_across_languages(isolated_client, monkeypatch, first_msg, expected_lang, followup_msg):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestKeyForUnitTests12345")

    captured_system_prompts: list[str] = []
    captured_contents: list[list[str]] = []
    mock_client = MagicMock()
    mock_client.aio.models.list = AsyncMock(
        return_value=_make_async_pager(
            [SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"])]
        )
    )

    async def fake_generate_content(*, model, contents, config):
        sys_prompt = getattr(config, "system_instruction", "") or ""
        if "safety triage classifier" in sys_prompt.lower():
            return _make_gemini_response(json.dumps({"is_crisis": False, "reason": "ordinary"}))
        captured_system_prompts.append(sys_prompt)
        captured_contents.append(_content_texts(contents))
        return _make_gemini_response(
            json.dumps(
                {
                    "emotion": "Stress",
                    "language": expected_lang,
                    "script_style": ai.get_script_style(expected_lang),
                    "reply": f"[{expected_lang}] Supportive contextual response.",
                }
            )
        )

    mock_client.aio.models.generate_content = AsyncMock(side_effect=fake_generate_content)
    monkeypatch.setattr(ai, "get_gemini_client", lambda: mock_client)

    # Turn 1: locks conversation_language permanently
    r1 = isolated_client.post("/chat", json={"message": first_msg})
    assert r1.status_code == 200
    d1 = r1.json()
    conv_id = d1["conversation_id"]
    assert d1["conversation_language"] == expected_lang
    assert d1["language_locked"] is True

    # Turn 2: different-language / English words MUST NOT change locked language
    r2 = isolated_client.post("/chat", json={"conversation_id": conv_id, "message": followup_msg})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["conversation_language"] == expected_lang
    assert d2["language_locked"] is True
    assert expected_lang in captured_system_prompts[-1]

    # Turn 3: short reply "Okay" keeps locked language and passes full conversation history
    r3 = isolated_client.post("/chat", json={"conversation_id": conv_id, "message": "Okay"})
    assert r3.status_code == 200
    assert r3.json()["conversation_language"] == expected_lang
    history_contents = captured_contents[-1]
    assert first_msg in history_contents
    assert followup_msg in history_contents

    # History restores saved conversation_language & script_style
    hist = isolated_client.get(f"/history/{conv_id}").json()["conversation"]
    assert hist["conversation_language"] == expected_lang
    assert hist["script_style"] == ai.get_script_style(expected_lang)
    assert hist["language_locked"] is True


def test_ambiguous_short_opener_and_explicit_language_change(isolated_client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestKeyForUnitTests12345")

    mock_client = MagicMock()
    mock_client.aio.models.list = AsyncMock(
        return_value=_make_async_pager(
            [SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"])]
        )
    )

    async def fake_generate_content(*, model, contents, config):
        sys_prompt = getattr(config, "system_instruction", "") or ""
        if "safety triage classifier" in sys_prompt.lower():
            return _make_gemini_response(json.dumps({"is_crisis": False, "reason": "ok"}))
        return _make_gemini_response(
            json.dumps({"emotion": "Neutral", "language": "English", "reply": "Hey there! How are you feeling?"})
        )

    mock_client.aio.models.generate_content = AsyncMock(side_effect=fake_generate_content)
    monkeypatch.setattr(ai, "get_gemini_client", lambda: mock_client)

    # Short ambiguous opener "hi" or emoji does NOT lock English prematurely
    r1 = isolated_client.post("/chat", json={"message": "hi 😊"})
    assert r1.status_code == 200
    conv_id = r1.json()["conversation_id"]
    assert r1.json()["language_locked"] is False

    # First meaningful message in Tanglish locks Tanglish!
    r2 = isolated_client.post("/chat", json={"conversation_id": conv_id, "message": "Neeyum enna judge pannuva?"})
    assert r2.status_code == 200
    assert r2.json()["conversation_language"] == "Tanglish"
    assert r2.json()["language_locked"] is True

    # Explicit language change updates locked language
    r3 = isolated_client.post("/chat", json={"conversation_id": conv_id, "message": "Change to English."})
    assert r3.status_code == 200
    assert r3.json()["conversation_language"] == "English"
    assert r3.json()["language_locked"] is True


def test_context_pronouns_and_10_emotions_separate_from_language(isolated_client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestKeyForUnitTests12345")
    captured_turns: list[list[str]] = []
    mock_client = MagicMock()
    mock_client.aio.models.list = AsyncMock(
        return_value=_make_async_pager(
            [SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"])]
        )
    )

    async def fake_generate_content(*, model, contents, config):
        sys_prompt = getattr(config, "system_instruction", "") or ""
        if "safety triage classifier" in sys_prompt.lower():
            return _make_gemini_response(json.dumps({"is_crisis": False, "reason": "ok"}))
        texts = _content_texts(contents)
        captured_turns.append(texts)
        if len(captured_turns) == 1:
            return _make_gemini_response(json.dumps({"emotion": "Loneliness", "language": "English", "reply": "That sounds upsetting. What happened?"}))
        return _make_gemini_response(json.dumps({"emotion": "Hopelessness", "language": "English", "reply": "Three days without hearing from her can hurt. Did something happen before she stopped talking?"}))

    mock_client.aio.models.generate_content = AsyncMock(side_effect=fake_generate_content)
    monkeypatch.setattr(ai, "get_gemini_client", lambda: mock_client)

    r1 = isolated_client.post("/chat", json={"message": "My friend ignored me."})
    conv_id = r1.json()["conversation_id"]
    assert r1.json()["detected_emotion"] == "Loneliness"

    r2 = isolated_client.post("/chat", json={"conversation_id": conv_id, "message": "She hasn't spoken to me for three days."})
    assert r2.status_code == 200
    assert r2.json()["detected_emotion"] == "Hopelessness"
    assert r2.json()["conversation_language"] == "English"
    assert any("My friend ignored me." in t for t in captured_turns[1])


@pytest.mark.parametrize(
    ("crisis_msg", "expected_lang"),
    [
        ("Enaku suicide panna thonuthu.", "Tanglish"),
        ("Life la irunthu poidanum pola iruku.", "Tanglish"),
        ("I don't want to live anymore.", "English"),
        ("Nobody would miss me if I was gone.", "English"),
        ("எனக்கு வாழ பிடிக்கல தற்கொலை பண்ணிக்கணும் போல இருக்கு", "Tamil"),
        ("Mujhe jeene ka koi matlab nahi lagta suicide karna hai.", "Romanized Hindi"),
        ("No quiero vivir más, quiero quitarme la vida.", "Spanish"),
        ("أريد أن أموت لا أريد أن أعيش", "Arabic"),
    ],
)
def test_multilingual_crisis_safety_asks_immediate_danger_and_keeps_language(isolated_client, crisis_msg, expected_lang):
    res = isolated_client.post("/chat", json={"message": crisis_msg})
    assert res.status_code == 200
    data = res.json()
    assert data["is_crisis"] is True
    assert data["crisis_active"] is True
    assert data["detected_emotion"] == "Crisis concern"
    assert data["conversation_language"] == expected_lang
    reply = data["assistant_message"]["content"]
    assert "14416" in reply
    assert "112" in reply


def test_crisis_followup_hold_ignores_hi_okay_and_topic_change(isolated_client):
    r1 = isolated_client.post("/chat", json={"message": "Enaku suicide panna thonuthu."})
    conv_id = r1.json()["conversation_id"]
    assert r1.json()["is_crisis"] is True
    assert r1.json()["conversation_language"] == "Tanglish"

    for msg in ("Hi", "Okay", "Let's talk about movies"):
        r_follow = isolated_client.post("/chat", json={"conversation_id": conv_id, "message": msg})
        assert r_follow.status_code == 200
        d = r_follow.json()
        assert d["is_crisis"] is True
        assert d["crisis_active"] is True
        assert d["conversation_language"] == "Tanglish"
        assert "14416" in d["assistant_message"]["content"]


def test_api_failure_handled_honestly_and_empty_rejected(isolated_client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestKeyForUnitTests12345")
    assert isolated_client.post("/chat", json={"message": "   "}).status_code == 422

    async def raise_timeout(*args, **kwargs):
        raise ai.AIServiceError("The Gemini AI service timed out or could not be reached. Please try again.")

    mock_client = MagicMock()
    mock_client.aio.models.list = AsyncMock(
        return_value=_make_async_pager(
            [SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"])]
        )
    )
    monkeypatch.setattr(ai, "get_gemini_client", lambda: mock_client)
    monkeypatch.setattr(
        safety,
        "evaluate_safety",
        AsyncMock(return_value=safety.SafetyCheckResult(is_crisis=False, crisis_active=False, source="test")),
    )
    monkeypatch.setattr(ai, "generate_counseling_reply", raise_timeout)

    res = isolated_client.post("/chat", json={"message": "I need someone to talk to."})
    assert res.status_code == 502
    assert "timed out" in res.json()["detail"].lower()


def test_new_chat_isolates_conversations_and_languages(isolated_client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestKeyForUnitTests12345")

    seen_histories: list[list[str]] = []
    mock_client = MagicMock()
    mock_client.aio.models.list = AsyncMock(
        return_value=_make_async_pager(
            [SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"])]
        )
    )

    async def fake_generate_content(*, model, contents, config):
        sys_prompt = getattr(config, "system_instruction", "") or ""
        if "safety triage classifier" in sys_prompt.lower():
            return _make_gemini_response(json.dumps({"is_crisis": False, "reason": "ok"}))
        seen_histories.append(_content_texts(contents))
        return _make_gemini_response(
            json.dumps(
                {
                    "emotion": "Neutral",
                    "language": "Tanglish" if "Tanglish" in sys_prompt else "English",
                    "reply": "Illai, naan unna judge panna maaten." if "Tanglish" in sys_prompt else "Hello! How are you feeling today?",
                }
            )
        )

    mock_client.aio.models.generate_content = AsyncMock(side_effect=fake_generate_content)
    monkeypatch.setattr(ai, "get_gemini_client", lambda: mock_client)

    # Conversation 1: Tanglish direct question
    c1 = isolated_client.post("/history/new").json()["conversation"]
    r1 = isolated_client.post(
        "/chat",
        json={"conversation_id": c1["id"], "message": "Neeyum enna judge pannuva?"},
    )
    assert r1.status_code == 200
    assert r1.json()["conversation_language"] == "Tanglish"
    assert "judge" in r1.json()["assistant_message"]["content"].lower()

    # Click New Chat -> creates separate Conversation 2 without deleting Conversation 1
    c2 = isolated_client.post("/history/new").json()["conversation"]
    assert c2["id"] != c1["id"]
    assert c2["language_locked"] is False

    r2 = isolated_client.post(
        "/chat",
        json={"conversation_id": c2["id"], "message": "Hello, my name is Sai."},
    )
    assert r2.status_code == 200
    assert r2.json()["conversation_language"] == "English"
    # Ensure Conversation 1's messages were NOT mixed into Conversation 2's history
    assert not any("Neeyum enna judge pannuva?" in c for c in seen_histories[-1])

    # Both conversations remain saved in history
    saved_ids = {item["id"] for item in isolated_client.get("/history").json()["conversations"]}
    assert {c1["id"], c2["id"]}.issubset(saved_ids)


def test_resolve_verified_model_enforces_free_tier_and_falls_back_to_flash(monkeypatch):
    ai._VERIFIED_MODEL_CACHE.clear()
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestVerify12345")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-nonexistent-flash")

    mock_client = MagicMock()
    mock_client.aio.models.list = AsyncMock(
        return_value=_make_async_pager(
            [
                SimpleNamespace(name="models/gemini-2.5-pro", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-2.5-flash-lite", supported_actions=["generateContent"]),
            ]
        )
    )
    resolved = asyncio.run(ai.resolve_verified_model(mock_client))
    assert resolved == "gemini-2.5-flash-lite"

    # Paid-only model configured explicitly is rejected
    ai._VERIFIED_MODEL_CACHE.clear()
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")
    with pytest.raises(ai.AIServiceError, match="free-tier"):
        asyncio.run(ai.resolve_verified_model(mock_client))


def test_load_backend_env_handles_bom_quotes_and_bearer(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('\ufeffGEMINI_API_KEY="AIzaBomTestKey12345"\nGEMINI_MODEL=gemini-2.5-flash-lite\n', encoding="utf-8")

    loaded = ai.load_backend_env(env_file)
    assert loaded == env_file
    assert ai.is_gemini_configured() is True
    assert ai.get_api_key() == "AIzaBomTestKey12345"
    assert ai.get_model_name() == "gemini-2.5-flash-lite"


def test_gemini_error_classes_map_cleanly(monkeypatch):
    ai._VERIFIED_MODEL_CACHE.clear()
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestError12345")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")

    mock_client = MagicMock()
    mock_client.aio.models.list = AsyncMock(
        return_value=_make_async_pager(
            [SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"])]
        )
    )

    # Quota / rate limit (429 RESOURCE_EXHAUSTED)
    err_429 = genai_errors.APIError(
        429,
        {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded for free tier."}},
    )
    mock_client.aio.models.generate_content = AsyncMock(side_effect=err_429)
    with pytest.raises(ai.AIServiceError, match="free-tier quota"):
        asyncio.run(
            ai.generate_counseling_reply(
                "Hi", [], target_language="English", script_style="Latin", language_locked=True, client=mock_client
            )
        )

    # Invalid key (400 API_KEY_INVALID)
    err_400 = genai_errors.APIError(
        400,
        {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "API key not valid. Please pass a valid API key."}},
    )
    mock_client.aio.models.generate_content = AsyncMock(side_effect=err_400)
    with pytest.raises(ai.AIServiceError, match="invalid, expired, or unauthorized"):
        asyncio.run(
            ai.generate_counseling_reply(
                "Hi", [], target_language="English", script_style="Latin", language_locked=True, client=mock_client
            )
        )

    # Unavailable model (404 NOT_FOUND)
    err_404 = genai_errors.APIError(
        404,
        {"error": {"code": 404, "status": "NOT_FOUND", "message": "Model not found."}},
    )
    mock_client.aio.models.generate_content = AsyncMock(side_effect=err_404)
    with pytest.raises(ai.AIServiceError, match="not available"):
        asyncio.run(
            ai.generate_counseling_reply(
                "Hi", [], target_language="English", script_style="Latin", language_locked=True, client=mock_client
            )
        )


def test_welcome_screen_first_and_header_only_new_chat_button(isolated_client):
    html = isolated_client.get("/", headers={"Accept": "text/html"}).text
    assert "Your Mind Matters." in html
    assert "A safe space to talk, share and feel heard." in html
    assert 'id="start-btn"' in html
    assert 'id="app-shell" class="app-shell hidden"' in html
    assert "chat-input" in html
    assert "send-btn" in html

    header_match = re.search(r'<header class="chat-header">(.*?)</header>', html, re.DOTALL)
    assert header_match is not None
    header_html = header_match.group(1)
    buttons_in_header = re.findall(r"<button\b[^>]*>(.*?)</button>", header_html, re.DOTALL)
    assert len(buttons_in_header) == 1
    assert "New Chat" in buttons_in_header[0]

    for banned in (
        "Local Demo Mode",
        "Auto Detect",
        "lang-picker",
        "settings-form",
        "clear-chat-btn",
        "online-status-badge",
        "Mood Tracker",
        ">About<",
        ">Settings<",
        ">Clear<",
    ):
        assert banned not in html


def test_chat_stream_delivers_progressive_chunks_without_duplicate_llm_calls(isolated_client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestStreamKey12345")
    call_count = 0

    mock_client = MagicMock()
    mock_client.aio.models.list = AsyncMock(
        return_value=_make_async_pager(
            [SimpleNamespace(name="models/gemini-3.5-flash-lite", supported_actions=["generateContent"])]
        )
    )

    async def fake_stream(*, model, contents, config):
        nonlocal call_count
        call_count += 1
        return _make_async_pager(
            [
                SimpleNamespace(text="EMOTION: Stress\nEnna "),
                SimpleNamespace(text="aachu Sai? "),
                SimpleNamespace(text="Konjam sollu."),
            ]
        )

    mock_client.aio.models.generate_content_stream = AsyncMock(side_effect=fake_stream)
    monkeypatch.setattr(ai, "get_gemini_client", lambda: mock_client)

    with isolated_client.stream(
        "POST",
        "/chat/stream",
        json={"message": "Hii naan Sai. Enaku exam stress ah iruku."},
    ) as res:
        assert res.status_code == 200
        events = [
            json.loads(line[5:].strip())
            for line in res.iter_lines()
            if line.startswith("data:")
        ]

    deltas = [e["text"] for e in events if e["type"] == "delta"]
    done_events = [e for e in events if e["type"] == "done"]
    assert call_count == 1
    assert "".join(deltas) == "Enna aachu Sai? Konjam sollu."
    assert len(done_events) == 1
    assert done_events[0]["conversation_language"] == "Tanglish"
    assert done_events[0]["detected_emotion"] == "Stress"
    assert "EMOTION:" not in done_events[0]["assistant_message"]["content"]


def test_subtle_hopelessness_triggers_llm_safety_triage_and_transient_retry(monkeypatch):
    ai._VERIFIED_MODEL_CACHE.clear()
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestRetryKey12345")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    mock_client = MagicMock()
    mock_client.aio.models.list = AsyncMock(
        return_value=_make_async_pager(
            [SimpleNamespace(name="models/gemini-3.5-flash-lite", supported_actions=["generateContent"])]
        )
    )
    mock_client.aio.models.generate_content = AsyncMock(
        return_value=_make_gemini_response(json.dumps({"is_crisis": True, "reason": "burden"}))
    )
    assert safety.needs_llm_safety_triage("I feel like a burden to everyone around me.") is True
    assert safety.needs_llm_safety_triage("I have exam stress tomorrow.") is False
    flagged = asyncio.run(
        safety.check_crisis_with_llm(
            "I feel like a burden to everyone around me.",
            [],
            mock_client,
            "gemini-3.5-flash-lite",
        )
    )
    assert flagged is True

    attempts = 0

    async def flaky_once(*, model, contents, config):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise genai_errors.APIError(
                503,
                {"error": {"code": 503, "status": "UNAVAILABLE", "message": "Temporary spike"}},
            )
        return _make_gemini_response(
            json.dumps({"emotion": "Neutral", "language": "English", "reply": "I'm here with you."})
        )

    mock_client.aio.models.generate_content = AsyncMock(side_effect=flaky_once)
    out = asyncio.run(
        ai.generate_counseling_reply(
            "Hello",
            [],
            target_language="English",
            script_style="Latin",
            language_locked=True,
            client=mock_client,
        )
    )
    assert attempts == 2
    assert out["reply"] == "I'm here with you."


def test_hii_gud_then_tanglish_locks_tanglish_not_english(isolated_client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestShortMsgKey12345")

    captured_prompts: list[str] = []
    mock_client = MagicMock()
    mock_client.aio.models.list = AsyncMock(
        return_value=_make_async_pager(
            [SimpleNamespace(name="models/gemini-3.5-flash-lite", supported_actions=["generateContent"])]
        )
    )

    async def fake_create(*, model, contents, config):
        sys_prompt = getattr(config, "system_instruction", "") or ""
        captured_prompts.append(sys_prompt)
        reply = (
            "Ennaala purinjukka mudiyudhu. Ippo unakku stress varradhukku enna reason?"
            if "Tanglish" in sys_prompt
            else "Hi there! How are you feeling today?"
        )
        return _make_gemini_response(
            json.dumps({"emotion": "Stress" if "Tanglish" in sys_prompt else "Neutral", "language": "Tanglish" if "Tanglish" in sys_prompt else "English", "reply": reply})
        )

    mock_client.aio.models.generate_content = AsyncMock(side_effect=fake_create)
    monkeypatch.setattr(ai, "get_gemini_client", lambda: mock_client)

    # Turn 1: "HII" -> pending (NOT locked)
    r1 = isolated_client.post("/chat", json={"message": "HII"})
    assert r1.status_code == 200
    d1 = r1.json()
    conv_id = d1["conversation_id"]
    assert d1["language_locked"] is False

    # Turn 2: "GUD" -> STILL pending (MUST NOT lock English)
    r2 = isolated_client.post("/chat", json={"conversation_id": conv_id, "message": "GUD"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["language_locked"] is False

    # Turn 3: "ENAKU ORU MAARI STRESSED AH IRUKU" -> detects & locks Tanglish!
    r3 = isolated_client.post(
        "/chat",
        json={"conversation_id": conv_id, "message": "ENAKU ORU MAARI STRESSED AH IRUKU"},
    )
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["conversation_language"] == "Tanglish"
    assert d3["language_locked"] is True
    assert "Respond ONLY in Tanglish" in captured_prompts[-1]

    # Turn 4: short "Hmm" stays Tanglish
    r4 = isolated_client.post("/chat", json={"conversation_id": conv_id, "message": "Hmm"})
    assert r4.status_code == 200
    assert r4.json()["conversation_language"] == "Tanglish"
    assert r4.json()["language_locked"] is True

    # Direct detector verification across informal Tanglish & Romanized inputs
    assert ai.detect_language_and_script("Manasu sari illa")[0] == "Tanglish"
    assert ai.detect_language_and_script("Naan romba tired ah iruken")[0] == "Tanglish"
    assert ai.detect_language_and_script("Enna panrathu nu therila")[0] == "Tanglish"
    assert ai.detect_language_and_script("Mujhe bahut tension ho raha hai")[0] == "Romanized Hindi"
    assert ai.detect_language_and_script("I feel lonely")[0] == "English"
