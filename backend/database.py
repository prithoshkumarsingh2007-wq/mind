"""SQLite persistence layer for MindCare conversations, memory state, messages, and mood entries."""

from __future__ import annotations

import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "mindcare.db"

MOOD_EMOJIS: dict[str, str] = {
    "Happy": "😊",
    "Sad": "😢",
    "Anxious": "😰",
    "Angry": "😡",
    "Tired": "😴",
    "Normal": "😐",
}


def get_db_path() -> Path:
    """Resolve SQLite database path from environment or default."""
    env_path = os.getenv("DATABASE_PATH", "").strip()
    if not env_path:
        return DEFAULT_DB_PATH
    candidate = Path(env_path)
    if candidate.is_absolute():
        return candidate
    return BASE_DIR / candidate


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Yield a configured SQLite connection with foreign keys enabled."""
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    cols = {
        row["name"]
        for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
    }
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def init_db() -> None:
    """Create MindCare SQLite tables and apply lightweight schema migrations."""
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                user_name TEXT NOT NULL DEFAULT '',
                preferred_language TEXT NOT NULL DEFAULT 'auto',
                conversation_language TEXT NOT NULL DEFAULT '',
                detected_language TEXT NOT NULL DEFAULT '',
                script_style TEXT NOT NULL DEFAULT '',
                language_locked INTEGER NOT NULL DEFAULT 0,
                crisis_active INTEGER NOT NULL DEFAULT 0,
                crisis_checked_turns INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                emotion TEXT,
                language TEXT DEFAULT 'English',
                is_crisis INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_conversation_id
                ON messages(conversation_id, id);

            CREATE INDEX IF NOT EXISTS idx_conversations_updated_at
                ON conversations(updated_at DESC);

            CREATE TABLE IF NOT EXISTS mood_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mood TEXT NOT NULL,
                emoji TEXT NOT NULL,
                note TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );
            """
        )

        # Safe column migrations for pre-existing databases.
        _ensure_column(conn, "conversations", "user_name", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "conversations", "preferred_language", "TEXT NOT NULL DEFAULT 'auto'")
        _ensure_column(conn, "conversations", "conversation_language", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "conversations", "detected_language", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "conversations", "script_style", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "conversations", "language_locked", "INTEGER NOT NULL DEFAULT 0")
        conn.execute(
            """
            UPDATE conversations
            SET conversation_language = detected_language
            WHERE conversation_language = '' AND detected_language != ''
            """
        )
        _ensure_column(conn, "conversations", "crisis_active", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "conversations", "crisis_checked_turns", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "messages", "language", "TEXT DEFAULT 'English'")

        # Migrate legacy 'moods' table rows if present from an earlier run.
        legacy = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='moods'"
        ).fetchone()
        if legacy is not None:
            conn.execute(
                """
                INSERT INTO mood_records (mood, emoji, note, created_at)
                SELECT mood, emoji, note, created_at FROM moods
                """
            )
            conn.execute("DROP TABLE moods")


def _derive_title(text: str) -> str:
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return "New Conversation"
    if len(cleaned) <= 44:
        return cleaned
    return cleaned[:41].rstrip() + "..."


def create_conversation(
    title: str = "New Conversation",
    conversation_id: str | None = None,
    preferred_language: str = "auto",
) -> dict[str, Any]:
    """Create and return a new conversation record."""
    conv_id = conversation_id or uuid.uuid4().hex[:12]
    now = _utc_now_iso()
    pref = (preferred_language or "auto").strip() or "auto"
    is_manual = pref != "auto"
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO conversations (
                id, title, user_name, preferred_language,
                conversation_language, detected_language, script_style, language_locked,
                crisis_active, crisis_checked_turns, created_at, updated_at
            )
            VALUES (?, ?, '', ?, ?, ?, '', ?, 0, 0, ?, ?)
            """,
            (
                conv_id,
                title,
                pref,
                pref if is_manual else "",
                pref if is_manual else "",
                int(is_manual),
                now,
                now,
            ),
        )
    return {
        "id": conv_id,
        "title": title,
        "user_name": "",
        "preferred_language": pref,
        "conversation_language": pref if is_manual else "",
        "detected_language": pref if is_manual else "",
        "script_style": "",
        "language_locked": is_manual,
        "crisis_active": False,
        "crisis_checked_turns": 0,
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }


def get_conversation(conversation_id: str) -> dict[str, Any] | None:
    """Fetch a conversation, its memory metadata, and ordered messages."""
    with get_connection() as conn:
        conv_row = conn.execute(
            """
            SELECT id, title, user_name, preferred_language,
                   conversation_language, detected_language, script_style, language_locked,
                   crisis_active, crisis_checked_turns, created_at, updated_at
            FROM conversations
            WHERE id = ?
            """,
            (conversation_id,),
        ).fetchone()
        if conv_row is None:
            return None

        msg_rows = conn.execute(
            """
            SELECT id, conversation_id, role, content, emotion, language, is_crisis, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,),
        ).fetchall()

    messages = [
        {
            "id": row["id"],
            "conversation_id": row["conversation_id"],
            "role": row["role"],
            "content": row["content"],
            "emotion": row["emotion"],
            "language": row["language"] or "English",
            "is_crisis": bool(row["is_crisis"]),
            "created_at": row["created_at"],
        }
        for row in msg_rows
    ]
    conv_lang = conv_row["conversation_language"] or conv_row["detected_language"] or ""
    return {
        "id": conv_row["id"],
        "title": conv_row["title"],
        "user_name": conv_row["user_name"] or "",
        "preferred_language": conv_row["preferred_language"] or "auto",
        "conversation_language": conv_lang,
        "detected_language": conv_lang,
        "script_style": conv_row["script_style"] or "",
        "language_locked": bool(conv_row["language_locked"]),
        "crisis_active": bool(conv_row["crisis_active"]),
        "crisis_checked_turns": int(conv_row["crisis_checked_turns"] or 0),
        "created_at": conv_row["created_at"],
        "updated_at": conv_row["updated_at"],
        "messages": messages,
    }


def update_conversation_state(
    conversation_id: str,
    *,
    user_name: str | None = None,
    preferred_language: str | None = None,
    conversation_language: str | None = None,
    detected_language: str | None = None,
    script_style: str | None = None,
    language_locked: bool | None = None,
    crisis_active: bool | None = None,
    crisis_checked_turns: int | None = None,
) -> None:
    """Update persistent memory, language lock, and safety flags on a conversation."""
    updates: list[str] = []
    params: list[Any] = []

    if user_name is not None:
        updates.append("user_name = ?")
        params.append(user_name.strip())
    if preferred_language is not None:
        updates.append("preferred_language = ?")
        params.append(preferred_language.strip() or "auto")
    if conversation_language is not None:
        updates.append("conversation_language = ?")
        params.append(conversation_language.strip())
    if detected_language is not None:
        updates.append("detected_language = ?")
        params.append(detected_language.strip())
    if script_style is not None:
        updates.append("script_style = ?")
        params.append(script_style.strip())
    if language_locked is not None:
        updates.append("language_locked = ?")
        params.append(int(language_locked))
    if crisis_active is not None:
        updates.append("crisis_active = ?")
        params.append(int(crisis_active))
    if crisis_checked_turns is not None:
        updates.append("crisis_checked_turns = ?")
        params.append(int(crisis_checked_turns))

    if not updates:
        return

    updates.append("updated_at = ?")
    params.append(_utc_now_iso())
    params.append(conversation_id)

    with get_connection() as conn:
        conn.execute(
            f"UPDATE conversations SET {', '.join(updates)} WHERE id = ?",
            tuple(params),
        )


def list_conversations() -> list[dict[str, Any]]:
    """Return all saved conversations ordered by most recently updated."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                c.id,
                c.title,
                c.user_name,
                c.preferred_language,
                c.conversation_language,
                c.detected_language,
                c.script_style,
                c.language_locked,
                c.crisis_active,
                c.created_at,
                c.updated_at,
                COUNT(m.id) AS message_count,
                (
                    SELECT content FROM messages
                    WHERE conversation_id = c.id
                    ORDER BY id DESC LIMIT 1
                ) AS last_message,
                (
                    SELECT emotion FROM messages
                    WHERE conversation_id = c.id AND emotion IS NOT NULL
                    ORDER BY id DESC LIMIT 1
                ) AS last_emotion
            FROM conversations c
            LEFT JOIN messages m ON m.conversation_id = c.id
            GROUP BY c.id
            ORDER BY c.updated_at DESC, c.rowid DESC
            """
        ).fetchall()

    return [
        {
            "id": row["id"],
            "title": row["title"],
            "user_name": row["user_name"] or "",
            "preferred_language": row["preferred_language"] or "auto",
            "conversation_language": row["conversation_language"] or row["detected_language"] or "",
            "detected_language": row["conversation_language"] or row["detected_language"] or "",
            "script_style": row["script_style"] or "",
            "language_locked": bool(row["language_locked"]),
            "crisis_active": bool(row["crisis_active"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "message_count": row["message_count"],
            "last_message": row["last_message"] or "",
            "last_emotion": row["last_emotion"],
        }
        for row in rows
    ]


def add_message(
    conversation_id: str,
    role: str,
    content: str,
    emotion: str | None = None,
    language: str = "English",
    is_crisis: bool = False,
) -> dict[str, Any]:
    """Insert a message into a conversation and update conversation metadata."""
    now = _utc_now_iso()
    with get_connection() as conn:
        conv_row = conn.execute(
            "SELECT title FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
        if conv_row is None:
            raise ValueError(f"Conversation '{conversation_id}' does not exist.")

        cursor = conn.execute(
            """
            INSERT INTO messages (
                conversation_id, role, content, emotion, language, is_crisis, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (conversation_id, role, content, emotion, language, int(is_crisis), now),
        )
        message_id = cursor.lastrowid

        new_title = conv_row["title"]
        if role == "user" and conv_row["title"] == "New Conversation":
            new_title = _derive_title(content)

        conn.execute(
            """
            UPDATE conversations
            SET title = ?, updated_at = ?
            WHERE id = ?
            """,
            (new_title, now, conversation_id),
        )

    return {
        "id": message_id,
        "conversation_id": conversation_id,
        "role": role,
        "content": content,
        "emotion": emotion,
        "language": language,
        "is_crisis": is_crisis,
        "created_at": now,
    }


def clear_conversation_messages(conversation_id: str) -> bool:
    """Remove all messages in an existing conversation and reset its memory & crisis state."""
    now = _utc_now_iso()
    with get_connection() as conn:
        conv_row = conn.execute(
            "SELECT id FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
        if conv_row is None:
            return False

        conn.execute(
            "DELETE FROM messages WHERE conversation_id = ?",
            (conversation_id,),
        )
        conn.execute(
            """
            UPDATE conversations
            SET title = ?, user_name = '', conversation_language = '',
                detected_language = '', script_style = '', language_locked = 0,
                crisis_active = 0, crisis_checked_turns = 0, updated_at = ?
            WHERE id = ?
            """,
            ("New Conversation", now, conversation_id),
        )
    return True


def delete_conversation(conversation_id: str) -> bool:
    """Delete a conversation and its messages. Returns True if removed."""
    with get_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM conversations WHERE id = ?",
            (conversation_id,),
        )
        return cursor.rowcount > 0


def clear_all_conversations() -> int:
    """Delete all saved conversations and messages. Returns number deleted."""
    with get_connection() as conn:
        cursor = conn.execute("DELETE FROM conversations")
        return cursor.rowcount


def add_mood(mood: str, note: str = "") -> dict[str, Any]:
    """Save a mood entry to SQLite."""
    if mood not in MOOD_EMOJIS:
        raise ValueError(f"Unsupported mood '{mood}'.")
    emoji = MOOD_EMOJIS[mood]
    now = _utc_now_iso()
    clean_note = note.strip()
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO mood_records (mood, emoji, note, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (mood, emoji, clean_note, now),
        )
        entry_id = cursor.lastrowid
    return {
        "id": entry_id,
        "mood": mood,
        "emoji": emoji,
        "note": clean_note,
        "created_at": now,
    }


def list_moods(limit: int = 100) -> list[dict[str, Any]]:
    """Return mood history ordered newest first."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, mood, emoji, note, created_at
            FROM mood_records
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [
        {
            "id": row["id"],
            "mood": row["mood"],
            "emoji": row["emoji"],
            "note": row["note"] or "",
            "created_at": row["created_at"],
        }
        for row in rows
    ]
