"""FastAPI backend for MindCare AI Mental Wellbeing Chatbot."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

import ai
import database
import safety

BACKEND_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"

load_dotenv(dotenv_path=BACKEND_DIR / ".env", override=False)
ai.load_backend_env(BACKEND_DIR / ".env")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_dotenv(dotenv_path=BACKEND_DIR / ".env", override=False)
    ai.load_backend_env(BACKEND_DIR / ".env")
    configured = ai.is_gemini_configured()
    print(f"GEMINI_API_KEY detected: {configured}", flush=True)
    database.init_db()
    if configured:
        try:
            await ai.resolve_verified_model(ai.get_gemini_client())
        except Exception:
            pass
    yield


app = FastAPI(
    title="MindCare API",
    description="Intelligent, multilingual, context-aware AI Mental Wellbeing Chatbot.",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=3000)
    conversation_id: str | None = Field(default=None, max_length=64)

    @field_validator("message")
    @classmethod
    def validate_non_empty_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Please enter a message before sending.")
        return cleaned


@app.get("/", include_in_schema=False)
async def root(request: Request) -> Any:
    """Serve MindCare frontend for browsers, or JSON health status for API clients."""
    accept = request.headers.get("accept", "")
    index_file = FRONTEND_DIR / "index.html"
    if "text/html" in accept and index_file.exists():
        return FileResponse(index_file)
    return {
        "app": "MindCare",
        "status": "ok",
        "ai_configured": ai.is_gemini_configured(),
        "provider": "gemini-free",
        "disclaimer": safety.SAFETY_DISCLAIMER,
    }


@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    """Return minimal service status and wellbeing disclaimer."""
    return {
        "status": "ok",
        "ai_configured": ai.is_gemini_configured(),
        "provider": "gemini-free",
        "disclaimer": safety.SAFETY_DISCLAIMER,
    }


async def _prepare_chat_turn(payload: ChatRequest) -> dict[str, Any]:
    """Load conversation state, resolve language lock, and enforce pre-response safety checks."""
    database.init_db()

    if payload.conversation_id:
        conversation = database.get_conversation(payload.conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        conv_id: str | None = conversation["id"]
        history_messages = conversation["messages"]
        stored_user_name = conversation["user_name"]
        prior_crisis_active = conversation["crisis_active"]
        prior_checked_turns = conversation["crisis_checked_turns"]
    else:
        conversation = None
        conv_id = None
        history_messages = []
        stored_user_name = ""
        prior_crisis_active = False
        prior_checked_turns = 0

    active_lang, script_style, lang_locked, is_explicit_switch = (
        ai.resolve_conversation_language(
            payload.message,
            conversation=conversation,
        )
    )
    safety_language = active_lang or "English"
    extracted_name = ai.extract_user_name(payload.message)
    active_user_name = extracted_name or stored_user_name

    client = ai.get_gemini_client() if ai.is_gemini_configured() else None
    triage_model = ai.DEFAULT_FREE_GEMINI_MODEL
    if client is not None:
        try:
            triage_model = await ai.resolve_verified_model(client)
        except ai.AIServiceError:
            candidate_model = ai.get_model_name()
            triage_model = (
                candidate_model
                if ai.is_free_tier_model(candidate_model)
                else ai.DEFAULT_FREE_GEMINI_MODEL
            )

    safety_result = await safety.evaluate_safety(
        message=payload.message,
        recent_history=history_messages,
        client=client,
        model=triage_model,
        language=safety_language,
        user_name=active_user_name,
        prior_crisis_active=prior_crisis_active,
    )

    if safety_result.is_crisis:
        if conv_id is None:
            conv_id = database.create_conversation()["id"]
        crisis_emotion = "Crisis concern"
        next_checked_turns = prior_checked_turns + 1
        database.update_conversation_state(
            conv_id,
            user_name=active_user_name,
            conversation_language=safety_language if lang_locked else "",
            detected_language=safety_language,
            script_style=script_style or ai.get_script_style(safety_language),
            language_locked=lang_locked,
            crisis_active=True,
            crisis_checked_turns=next_checked_turns,
        )

        user_msg = database.add_message(
            conversation_id=conv_id,
            role="user",
            content=payload.message,
            emotion=crisis_emotion,
            language=safety_language,
            is_crisis=True,
        )
        assistant_msg = database.add_message(
            conversation_id=conv_id,
            role="assistant",
            content=safety_result.response_text,
            emotion=crisis_emotion,
            language=safety_language,
            is_crisis=True,
        )
        updated_conv = database.get_conversation(conv_id)
        return {
            "crisis_payload": {
                "conversation_id": conv_id,
                "title": updated_conv["title"] if updated_conv else "Safety Support",
                "user_name": active_user_name,
                "conversation_language": safety_language,
                "script_style": script_style or ai.get_script_style(safety_language),
                "language_locked": lang_locked,
                "detected_emotion": crisis_emotion,
                "is_crisis": True,
                "crisis_active": True,
                "crisis_resources": safety.CRISIS_RESOURCES,
                "user_message": user_msg,
                "assistant_message": assistant_msg,
            }
        }

    if prior_crisis_active and not safety_result.crisis_active and conv_id is not None:
        database.update_conversation_state(
            conv_id,
            crisis_active=False,
            crisis_checked_turns=0,
        )

    return {
        "crisis_payload": None,
        "client": client,
        "conv_id": conv_id,
        "history_messages": history_messages,
        "active_lang": active_lang,
        "script_style": script_style,
        "lang_locked": lang_locked,
        "active_user_name": active_user_name,
        "is_explicit_switch": is_explicit_switch,
    }


def _persist_normal_turn(
    ctx: dict[str, Any],
    user_message: str,
    ai_result: dict[str, Any],
) -> dict[str, Any]:
    """Save a completed AI counselling exchange and return the API response payload."""
    conv_id = ctx["conv_id"] or database.create_conversation()["id"]
    active_lang = ctx["active_lang"]
    script_style = ctx["script_style"]
    lang_locked = ctx["lang_locked"]

    final_name = ai_result.get("user_name") or ctx["active_user_name"]
    final_lang = active_lang if lang_locked else (ai_result.get("language") or "")
    final_script = script_style if lang_locked else (ai_result.get("script_style") or "")
    detected_emotion = ai_result["emotion"]
    reply_text = ai_result["reply"]

    database.update_conversation_state(
        conv_id,
        user_name=final_name,
        conversation_language=final_lang if lang_locked else "",
        detected_language=final_lang,
        script_style=final_script,
        language_locked=lang_locked,
    )

    user_msg = database.add_message(
        conversation_id=conv_id,
        role="user",
        content=user_message,
        emotion=detected_emotion,
        language=final_lang or "English",
        is_crisis=False,
    )
    assistant_msg = database.add_message(
        conversation_id=conv_id,
        role="assistant",
        content=reply_text,
        emotion=detected_emotion,
        language=final_lang or "English",
        is_crisis=False,
    )
    updated_conv = database.get_conversation(conv_id)

    return {
        "conversation_id": conv_id,
        "title": updated_conv["title"] if updated_conv else "New Conversation",
        "user_name": final_name,
        "conversation_language": final_lang,
        "script_style": final_script,
        "language_locked": lang_locked,
        "detected_emotion": detected_emotion,
        "is_crisis": False,
        "crisis_active": False,
        "crisis_resources": [],
        "user_message": user_msg,
        "assistant_message": assistant_msg,
    }


def _not_configured_response() -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "code": "AI_NOT_CONFIGURED",
            "detail": (
                "MindCare AI is unable to respond right now because no Gemini API key is configured. "
                "Please add GEMINI_API_KEY in MindCare/backend/.env and restart the server."
            ),
        },
    )


@app.post("/chat")
async def chat_endpoint(payload: ChatRequest) -> Any:
    """Process a user message with safety priority, permanent language lock, and Gemini."""
    ctx = await _prepare_chat_turn(payload)
    if ctx["crisis_payload"] is not None:
        return ctx["crisis_payload"]

    client = ctx["client"]
    if client is None:
        return _not_configured_response()

    if ctx["conv_id"] is None:
        ctx["conv_id"] = database.create_conversation()["id"]

    try:
        ai_result = await ai.generate_counseling_reply(
            user_message=payload.message,
            conversation_history=ctx["history_messages"],
            target_language=ctx["active_lang"],
            script_style=ctx["script_style"],
            language_locked=ctx["lang_locked"],
            stored_user_name=ctx["active_user_name"],
            is_explicit_switch=ctx["is_explicit_switch"],
            client=client,
        )
    except ai.AIServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return _persist_normal_turn(ctx, payload.message, ai_result)


@app.post("/chat/stream")
async def chat_stream_endpoint(payload: ChatRequest) -> Any:
    """Stream AI counselling tokens progressively via Server-Sent Events (SSE)."""
    ctx = await _prepare_chat_turn(payload)
    if ctx["crisis_payload"] is not None:
        crisis_payload = ctx["crisis_payload"]

        async def crisis_stream():
            yield f"data: {json.dumps({'type': 'done', **crisis_payload})}\n\n"

        return StreamingResponse(
            crisis_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    client = ctx["client"]
    if client is None:
        return _not_configured_response()

    if ctx["conv_id"] is None:
        ctx["conv_id"] = database.create_conversation()["id"]

    async def event_generator():
        try:
            async for event in ai.stream_counseling_reply(
                user_message=payload.message,
                conversation_history=ctx["history_messages"],
                target_language=ctx["active_lang"],
                script_style=ctx["script_style"],
                language_locked=ctx["lang_locked"],
                stored_user_name=ctx["active_user_name"],
                is_explicit_switch=ctx["is_explicit_switch"],
                client=client,
            ):
                if event["type"] == "delta":
                    yield f"data: {json.dumps({'type': 'delta', 'text': event['text']})}\n\n"
                elif event["type"] == "done":
                    final_payload = _persist_normal_turn(ctx, payload.message, event)
                    yield f"data: {json.dumps({'type': 'done', **final_payload})}\n\n"
        except ai.AIServiceError as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/history")
async def get_history() -> dict[str, Any]:
    """Return list of saved conversations."""
    database.init_db()
    return {"conversations": database.list_conversations()}


@app.post("/history/new")
async def create_new_conversation() -> dict[str, Any]:
    """Create and return a fresh conversation ID without modifying prior conversations."""
    database.init_db()
    conversation = database.create_conversation()
    return {"conversation": conversation}


@app.get("/history/{conversation_id}")
async def get_conversation_detail(conversation_id: str) -> dict[str, Any]:
    """Return a single conversation and all saved messages."""
    database.init_db()
    conversation = database.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"conversation": conversation}


@app.delete("/history/{conversation_id}")
async def delete_history_item(conversation_id: str) -> dict[str, Any]:
    """Delete a saved conversation and its messages."""
    database.init_db()
    deleted = database.delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"deleted": True, "id": conversation_id}


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
