"""SQLite storage for users and the tables later milestones will fill.

The RAG index stays in Pinecone. This file only stores account and
application records. Every query that reads a user's document or
conversation also filters by that user's id.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import config


FEEDBACK_REASON_LABELS = {
    "incorrect_answer": "Incorrect answer",
    "irrelevant_answer": "Irrelevant answer",
    "missing_information": "Missing information",
    "incorrect_source": "Incorrect source",
    "poor_explanation": "Poor explanation",
    "other": "Other",
}


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    display_name TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS password_reset_tokens (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    expires_at TEXT NOT NULL,
    used_at TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_reset_tokens_user_id
    ON password_reset_tokens(user_id);

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    original_name TEXT NOT NULL,
    stored_name TEXT NOT NULL,
    file_type TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'processing', 'ready', 'failed')),
    indexed_chunks INTEGER NOT NULL DEFAULT 0,
    page_count INTEGER,
    insights_json TEXT,
    analysis_status TEXT NOT NULL DEFAULT 'not_started'
        CHECK (analysis_status IN ('not_started', 'processing', 'ready', 'failed')),
    analysis_error TEXT,
    error_message TEXT,
    uploaded_at TEXT NOT NULL,
    processed_at TEXT,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    UNIQUE (user_id, content_hash)
);

CREATE INDEX IF NOT EXISTS idx_documents_user_id ON documents(user_id);

CREATE TABLE IF NOT EXISTS document_processing_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    message TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_processing_document_id
    ON document_processing_records(document_id);

CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    selected_document_ids_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_conversations_user_id ON conversations(user_id);

CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    sources_json TEXT,
    confidence_json TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation_id
    ON chat_messages(conversation_id);
CREATE INDEX IF NOT EXISTS idx_messages_user_id ON chat_messages(user_id);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    conversation_id INTEGER,
    message_id INTEGER,
    rating TEXT NOT NULL CHECK (rating IN ('up', 'down')),
    comment TEXT,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    reason TEXT,
    sources_json TEXT NOT NULL DEFAULT '[]',
    resolved INTEGER NOT NULL DEFAULT 0 CHECK (resolved IN (0, 1)),
    resolved_at TEXT,
    resolved_by INTEGER,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE SET NULL,
    FOREIGN KEY (message_id) REFERENCES chat_messages(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_feedback_user_id ON feedback(user_id);
CREATE INDEX IF NOT EXISTS idx_feedback_created_at ON feedback(created_at);

CREATE TABLE IF NOT EXISTS study_sets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    mode TEXT NOT NULL,
    difficulty TEXT NOT NULL,
    document_ids_json TEXT NOT NULL,
    material_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_study_sets_user_created
    ON study_sets(user_id, created_at);

CREATE TABLE IF NOT EXISTS study_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    study_set_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    answers_json TEXT NOT NULL,
    correct_answers INTEGER NOT NULL,
    total_questions INTEGER NOT NULL,
    score_percent REAL NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (study_set_id) REFERENCES study_sets(id) ON DELETE CASCADE,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_study_attempts_set_created
    ON study_attempts(study_set_id, created_at);
CREATE INDEX IF NOT EXISTS idx_study_attempts_user
    ON study_attempts(user_id);

CREATE TABLE IF NOT EXISTS research_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    report_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_research_reports_user_created
    ON research_reports(user_id, created_at);
"""


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_connection():
    # A new connection per call avoids sharing one SQLite connection across requests.
    # The connection is closed here because sqlite3's own context manager only commits.
    Path(config.DATABASE_PATH).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(config.DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db():
    with get_connection() as connection:
        connection.executescript(SCHEMA)
        document_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(documents)")
        }
        migrations = {
            "indexed_chunks": "INTEGER NOT NULL DEFAULT 0",
            "page_count": "INTEGER",
            "insights_json": "TEXT",
            "analysis_status": "TEXT NOT NULL DEFAULT 'not_started'",
            "analysis_error": "TEXT",
        }
        for column, definition in migrations.items():
            if column not in document_columns:
                connection.execute(
                    "ALTER TABLE documents ADD COLUMN {} {}".format(
                        column, definition
                    )
                )
        conversation_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(conversations)")
        }
        if "selected_document_ids_json" not in conversation_columns:
            connection.execute(
                "ALTER TABLE conversations ADD COLUMN "
                "selected_document_ids_json TEXT NOT NULL DEFAULT '[]'"
            )
        feedback_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(feedback)")
        }
        feedback_migrations = {
            "reason": "TEXT",
            "sources_json": "TEXT NOT NULL DEFAULT '[]'",
            "resolved": "INTEGER NOT NULL DEFAULT 0",
            "resolved_at": "TEXT",
            "resolved_by": "INTEGER",
        }
        for column, definition in feedback_migrations.items():
            if column not in feedback_columns:
                connection.execute(
                    "ALTER TABLE feedback ADD COLUMN {} {}".format(
                        column, definition
                    )
                )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_feedback_rating_reason_created_at "
            "ON feedback(rating, reason, created_at)"
        )


def _as_dict(row):
    if row is None:
        return None
    return dict(row)


def create_user(email, password_hash, display_name, role="user"):
    if role not in ("user", "admin"):
        raise ValueError("Invalid role")
    timestamp = utc_now()
    try:
        with get_connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO users (email, password_hash, display_name, role, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (email, password_hash, display_name, role, timestamp, timestamp),
            )
            return cursor.lastrowid
    except sqlite3.IntegrityError:
        return None


def get_user_by_email(email):
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,),
        ).fetchone()
    return _as_dict(row)


def get_user_by_id(user_id):
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return _as_dict(row)


def update_password_hash(user_id, password_hash):
    with get_connection() as connection:
        connection.execute(
            "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
            (password_hash, utc_now(), user_id),
        )


def set_user_role(user_id, role):
    if role not in ("user", "admin"):
        raise ValueError("Invalid role")
    with get_connection() as connection:
        connection.execute(
            "UPDATE users SET role = ?, updated_at = ? WHERE id = ?",
            (role, utc_now(), user_id),
        )


def invalidate_reset_tokens(user_id):
    with get_connection() as connection:
        connection.execute(
            """
            UPDATE password_reset_tokens
            SET used_at = ?
            WHERE user_id = ? AND used_at IS NULL
            """,
            (utc_now(), user_id),
        )


def create_reset_token(user_id, token_hash, expires_at):
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        timestamp = utc_now()
        connection.execute(
            """
            UPDATE password_reset_tokens
            SET used_at = ?
            WHERE user_id = ? AND used_at IS NULL
            """,
            (timestamp, user_id),
        )
        connection.execute(
            """
            INSERT INTO password_reset_tokens
                (user_id, token_hash, expires_at, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, token_hash, expires_at, timestamp),
        )


def get_reset_token(token_hash):
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM password_reset_tokens WHERE token_hash = ?",
            (token_hash,),
        ).fetchone()
    return _as_dict(row)


def mark_reset_token_used(token_id):
    with get_connection() as connection:
        connection.execute(
            "UPDATE password_reset_tokens SET used_at = ? WHERE id = ?",
            (utc_now(), token_id),
        )


def consume_reset_token(token_id, password_hash):
    timestamp = utc_now()
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        record = connection.execute(
            """
            SELECT user_id FROM password_reset_tokens
            WHERE id = ? AND used_at IS NULL AND expires_at > ?
            """,
            (token_id, timestamp),
        ).fetchone()
        if record is None:
            return False
        cursor = connection.execute(
            "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
            (password_hash, timestamp, record["user_id"]),
        )
        if cursor.rowcount != 1:
            return False
        connection.execute(
            """
            UPDATE password_reset_tokens SET used_at = ?
            WHERE user_id = ? AND used_at IS NULL
            """,
            (timestamp, record["user_id"]),
        )
        return True


def create_document_record(
    user_id,
    original_name,
    stored_name,
    file_type,
    size_bytes,
    content_hash,
    status="pending",
):
    """Insert a document owned by one user. Duplicate file contents return None."""
    try:
        with get_connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO documents (
                    user_id, original_name, stored_name, file_type,
                    size_bytes, content_hash, status, uploaded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    original_name,
                    stored_name,
                    file_type,
                    size_bytes,
                    content_hash,
                    status,
                    utc_now(),
                ),
            )
            return cursor.lastrowid
    except sqlite3.IntegrityError:
        return None


def get_document_for_user(user_id, document_id):
    """Return a document only when it belongs to this user."""
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM documents WHERE id = ? AND user_id = ?",
            (document_id, user_id),
        ).fetchone()
    return _as_dict(row)


def list_documents_for_user(user_id):
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT * FROM documents
            WHERE user_id = ?
            ORDER BY uploaded_at DESC, id DESC
            """,
            (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_document_by_hash(user_id, content_hash):
    """Find this user's copy of a file. The same bytes may exist for another user."""
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM documents WHERE user_id = ? AND content_hash = ?",
            (user_id, content_hash),
        ).fetchone()
    return _as_dict(row)


def replace_document_file(
    user_id,
    document_id,
    original_name,
    stored_name,
    file_type,
    size_bytes,
    content_hash,
):
    """Point an owned document at a newly stored file and mark it for indexing."""
    timestamp = utc_now()
    with get_connection() as connection:
        cursor = connection.execute(
            """
            UPDATE documents
            SET original_name = ?, stored_name = ?, file_type = ?,
                size_bytes = ?, content_hash = ?, status = 'processing',
                indexed_chunks = 0, page_count = NULL, insights_json = NULL,
                analysis_status = 'not_started', analysis_error = NULL,
                error_message = NULL,
                uploaded_at = ?, processed_at = NULL
            WHERE id = ? AND user_id = ?
            """,
            (
                original_name,
                stored_name,
                file_type,
                size_bytes,
                content_hash,
                timestamp,
                document_id,
                user_id,
            ),
        )
        return cursor.rowcount == 1


def update_document_status(
    user_id, document_id, status, error_message=None, indexed_chunks=None
):
    if status not in ("pending", "processing", "ready", "failed"):
        raise ValueError("Invalid document status")
    if indexed_chunks is not None and (
        isinstance(indexed_chunks, bool)
        or not isinstance(indexed_chunks, int)
        or indexed_chunks < 0
    ):
        raise ValueError("Indexed chunk count must be a non-negative integer")
    if status != "ready" and indexed_chunks is not None:
        raise ValueError("Indexed chunk count can only be set for ready documents")
    processed_at = utc_now() if status in ("ready", "failed") else None
    with get_connection() as connection:
        cursor = connection.execute(
            """
            UPDATE documents
            SET status = ?, error_message = ?, processed_at = ?,
                indexed_chunks = CASE
                    WHEN ? = 'ready' THEN COALESCE(?, indexed_chunks)
                    ELSE 0
                END
            WHERE id = ? AND user_id = ?
            """,
            (
                status,
                error_message,
                processed_at,
                status,
                indexed_chunks,
                document_id,
                user_id,
            ),
        )
        return cursor.rowcount == 1


def update_document_analysis(
    user_id,
    document_id,
    status,
    page_count=None,
    insights_json=None,
    error_message=None,
):
    if status not in ("processing", "ready", "failed"):
        raise ValueError("Invalid document analysis status")
    if status == "ready" and (
        isinstance(page_count, bool)
        or not isinstance(page_count, int)
        or page_count < 1
        or not isinstance(insights_json, str)
        or not insights_json
    ):
        raise ValueError("Ready analysis requires a page count and insights")
    if status == "failed" and not error_message:
        raise ValueError("Failed analysis requires an error message")

    with get_connection() as connection:
        if status == "ready":
            cursor = connection.execute(
                """
                UPDATE documents
                SET analysis_status = ?, page_count = ?, insights_json = ?,
                    analysis_error = NULL
                WHERE id = ? AND user_id = ?
                """,
                (status, page_count, insights_json, document_id, user_id),
            )
        elif status == "processing":
            cursor = connection.execute(
                """
                UPDATE documents
                SET analysis_status = ?, analysis_error = NULL
                WHERE id = ? AND user_id = ?
                """,
                (status, document_id, user_id),
            )
        else:
            cursor = connection.execute(
                """
                UPDATE documents
                SET analysis_status = ?, analysis_error = ?
                WHERE id = ? AND user_id = ?
                """,
                (status, error_message, document_id, user_id),
            )
        return cursor.rowcount == 1


def delete_document_record(user_id, document_id):
    with get_connection() as connection:
        cursor = connection.execute(
            "DELETE FROM documents WHERE id = ? AND user_id = ?",
            (document_id, user_id),
        )
        return cursor.rowcount == 1


def dashboard_counts(user_id):
    with get_connection() as connection:
        documents = connection.execute(
            "SELECT COUNT(*) FROM documents WHERE user_id = ?",
            (user_id,),
        ).fetchone()[0]
        conversations = connection.execute(
            "SELECT COUNT(*) FROM conversations WHERE user_id = ?",
            (user_id,),
        ).fetchone()[0]
        questions = connection.execute(
            """
            SELECT COUNT(*) FROM chat_messages
            WHERE user_id = ? AND role = 'user'
            """,
            (user_id,),
        ).fetchone()[0]
    return {
        "documents": documents,
        "conversations": conversations,
        "questions": questions,
    }


def create_conversation(user_id, title="New chat"):
    """Open a chat only for an existing user. The title is stored with that user id."""
    if get_user_by_id(user_id) is None:
        return None
    cleaned = (title or "").strip() or "New chat"
    timestamp = utc_now()
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO conversations (user_id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, cleaned[:120], timestamp, timestamp),
        )
        return cursor.lastrowid


def get_conversation_for_user(user_id, conversation_id):
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
    return _as_dict(row)


def list_conversations_for_user(user_id, search_query=""):
    with get_connection() as connection:
        if search_query:
            rows = connection.execute(
                """
                SELECT conversations.* FROM conversations
                WHERE user_id = ?
                  AND (
                    instr(lower(title), lower(?)) > 0
                    OR EXISTS (
                        SELECT 1 FROM chat_messages
                        WHERE chat_messages.conversation_id = conversations.id
                          AND chat_messages.user_id = conversations.user_id
                          AND instr(lower(chat_messages.content), lower(?)) > 0
                    )
                  )
                ORDER BY updated_at DESC, id DESC
                """,
                (user_id, search_query, search_query),
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT * FROM conversations
                WHERE user_id = ?
                ORDER BY updated_at DESC, id DESC
                """,
                (user_id,),
            ).fetchall()
    return [dict(row) for row in rows]


def list_ready_documents_for_user(user_id):
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, original_name, insights_json FROM documents
            WHERE user_id = ? AND status = 'ready'
            ORDER BY original_name COLLATE NOCASE, id
            """,
            (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def update_conversation_document_selection(user_id, conversation_id, document_ids):
    if not isinstance(document_ids, list) or any(
        isinstance(document_id, bool)
        or not isinstance(document_id, int)
        or document_id < 1
        for document_id in document_ids
    ):
        raise ValueError("Document ids must be a list of positive integers")
    unique_ids = sorted(set(document_ids))
    with get_connection() as connection:
        if unique_ids:
            placeholders = ",".join("?" for _ in unique_ids)
            owned_count = connection.execute(
                """
                SELECT COUNT(*) FROM documents
                WHERE user_id = ? AND status = 'ready' AND id IN ({})
                """.format(placeholders),
                [user_id] + unique_ids,
            ).fetchone()[0]
            if owned_count != len(unique_ids):
                return False
        cursor = connection.execute(
            """
            UPDATE conversations
            SET selected_document_ids_json = ?, updated_at = ?
            WHERE id = ? AND user_id = ?
            """,
            (
                json.dumps(unique_ids),
                utc_now(),
                conversation_id,
                user_id,
            ),
        )
        return cursor.rowcount == 1


def rename_conversation(user_id, conversation_id, title):
    cleaned = (title or "").strip()
    if not cleaned:
        raise ValueError("Conversation title cannot be empty")
    with get_connection() as connection:
        cursor = connection.execute(
            """
            UPDATE conversations
            SET title = ?, updated_at = ?
            WHERE id = ? AND user_id = ?
            """,
            (cleaned[:120], utc_now(), conversation_id, user_id),
        )
        return cursor.rowcount == 1


def delete_conversation(user_id, conversation_id):
    with get_connection() as connection:
        cursor = connection.execute(
            "DELETE FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        )
        return cursor.rowcount == 1


def clear_conversation(user_id, conversation_id):
    timestamp = utc_now()
    with get_connection() as connection:
        owned = connection.execute(
            "SELECT id FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        if owned is None:
            return False
        connection.execute(
            "DELETE FROM chat_messages WHERE conversation_id = ? AND user_id = ?",
            (conversation_id, user_id),
        )
        connection.execute(
            """
            UPDATE conversations SET title = 'New chat', updated_at = ?
            WHERE id = ? AND user_id = ?
            """,
            (timestamp, conversation_id, user_id),
        )
        return True


def add_message(user_id, conversation_id, role, content, sources_json=None, confidence_json=None):
    """Store a turn only when the conversation belongs to this user."""
    if role not in ("user", "assistant"):
        raise ValueError("Invalid message role")
    if get_conversation_for_user(user_id, conversation_id) is None:
        return None
    timestamp = utc_now()
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO chat_messages (
                conversation_id, user_id, role, content,
                sources_json, confidence_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (conversation_id, user_id, role, content, sources_json, confidence_json, timestamp),
        )
        connection.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ? AND user_id = ?",
            (timestamp, conversation_id, user_id),
        )
        return cursor.lastrowid


def replace_user_message_and_add_answer(
    user_id,
    conversation_id,
    message_id,
    question,
    answer,
    sources_json,
    confidence_json,
):
    timestamp = utc_now()
    with get_connection() as connection:
        current = connection.execute(
            """
            SELECT chat_messages.content, conversations.title
            FROM chat_messages
            JOIN conversations
              ON conversations.id = chat_messages.conversation_id
             AND conversations.user_id = chat_messages.user_id
            WHERE chat_messages.id = ? AND chat_messages.conversation_id = ?
              AND chat_messages.user_id = ? AND chat_messages.role = 'user'
            """,
            (message_id, conversation_id, user_id),
        ).fetchone()
        if current is None:
            return None

        connection.execute(
            """
            UPDATE chat_messages
            SET content = ?, sources_json = NULL, confidence_json = NULL
            WHERE id = ? AND conversation_id = ? AND user_id = ? AND role = 'user'
            """,
            (question, message_id, conversation_id, user_id),
        )
        connection.execute(
            """
            DELETE FROM chat_messages
            WHERE conversation_id = ? AND user_id = ? AND id > ?
            """,
            (conversation_id, user_id, message_id),
        )
        cursor = connection.execute(
            """
            INSERT INTO chat_messages (
                conversation_id, user_id, role, content,
                sources_json, confidence_json, created_at
            )
            VALUES (?, ?, 'assistant', ?, ?, ?, ?)
            """,
            (
                conversation_id,
                user_id,
                answer,
                sources_json,
                confidence_json,
                timestamp,
            ),
        )
        title = current["title"]
        if title == current["content"][:120]:
            connection.execute(
                """
                UPDATE conversations SET title = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (question[:120], timestamp, conversation_id, user_id),
            )
        else:
            connection.execute(
                """
                UPDATE conversations SET updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (timestamp, conversation_id, user_id),
            )
        return cursor.lastrowid


def list_messages_for_user(user_id, conversation_id):
    if get_conversation_for_user(user_id, conversation_id) is None:
        return None
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT * FROM chat_messages
            WHERE conversation_id = ? AND user_id = ?
            ORDER BY id
            """,
            (conversation_id, user_id),
        ).fetchall()
    return [dict(row) for row in rows]


def get_feedback_context_for_user(user_id, message_id):
    """Return the question and assistant answer only for this user's message."""
    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT assistant.conversation_id, assistant.content AS answer,
                assistant.sources_json,
                (
                    SELECT question.content
                    FROM chat_messages AS question
                    WHERE question.conversation_id = assistant.conversation_id
                      AND question.user_id = assistant.user_id
                      AND question.role = 'user'
                      AND question.id < assistant.id
                    ORDER BY question.id DESC
                    LIMIT 1
                ) AS question
            FROM chat_messages AS assistant
            JOIN conversations
              ON conversations.id = assistant.conversation_id
             AND conversations.user_id = assistant.user_id
            WHERE assistant.id = ?
              AND assistant.user_id = ?
              AND assistant.role = 'assistant'
            """,
            (message_id, user_id),
        ).fetchone()
    context = _as_dict(row)
    if context is None or context["question"] is None:
        return None
    return context


def get_feedback_for_user_message(user_id, message_id):
    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT rating, comment, reason
            FROM feedback
            WHERE user_id = ? AND message_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (user_id, message_id),
        ).fetchone()
    return _as_dict(row)


def add_feedback(
    user_id,
    question,
    answer,
    rating,
    comment=None,
    conversation_id=None,
    message_id=None,
    reason=None,
    sources_json="[]",
):
    """Save feedback for this user. Linked chat rows must also belong to this user."""
    if rating not in ("up", "down"):
        raise ValueError("Invalid rating")
    if not isinstance(sources_json, str):
        raise ValueError("Feedback sources must be JSON text")
    try:
        parsed_sources = json.loads(sources_json)
    except json.JSONDecodeError as error:
        raise ValueError("Feedback sources must contain valid JSON") from error
    if not isinstance(parsed_sources, list) or any(
        not isinstance(source, dict) for source in parsed_sources
    ):
        raise ValueError("Feedback sources must be a JSON list of objects")
    if get_user_by_id(user_id) is None:
        return None
    if conversation_id is not None and get_conversation_for_user(user_id, conversation_id) is None:
        return None
    if message_id is not None:
        with get_connection() as connection:
            owned = connection.execute(
                "SELECT id FROM chat_messages WHERE id = ? AND user_id = ?",
                (message_id, user_id),
            ).fetchone()
        if owned is None:
            return None
    if rating == "down" and reason not in FEEDBACK_REASON_LABELS:
        raise ValueError("Negative feedback requires a valid reason")
    if rating == "up" and reason is not None:
        raise ValueError("Positive feedback does not accept a negative reason")
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO feedback (
                user_id, conversation_id, message_id, rating,
                comment, question, answer, reason, sources_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                conversation_id,
                message_id,
                rating,
                comment,
                question,
                answer,
                reason,
                sources_json,
                utc_now(),
            ),
        )
        return cursor.lastrowid


def add_processing_record(user_id, document_id, stage, status, message=None):
    """Attach a processing event only to a document this user owns."""
    if get_document_for_user(user_id, document_id) is None:
        return None
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO document_processing_records
                (document_id, stage, status, message, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (document_id, stage, status, message, utc_now()),
        )
        return cursor.lastrowid


def list_processing_records(user_id, document_id):
    if get_document_for_user(user_id, document_id) is None:
        return None
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT document_processing_records.*
            FROM document_processing_records
            JOIN documents ON documents.id = document_processing_records.document_id
            WHERE document_processing_records.document_id = ?
              AND documents.user_id = ?
            ORDER BY document_processing_records.id
            """,
            (document_id, user_id),
        ).fetchall()
    return [dict(row) for row in rows]


def admin_counts():
    active_since = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    with get_connection() as connection:
        users = connection.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        active_users = connection.execute(
            """
            SELECT COUNT(DISTINCT user_id)
            FROM (
                SELECT user_id FROM chat_messages WHERE created_at >= ?
                UNION
                SELECT user_id FROM documents WHERE uploaded_at >= ?
                UNION
                SELECT user_id FROM feedback WHERE created_at >= ?
            )
            """,
            (active_since, active_since, active_since),
        ).fetchone()[0]
        documents = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        conversations = connection.execute(
            "SELECT COUNT(*) FROM conversations"
        ).fetchone()[0]
        questions = connection.execute(
            "SELECT COUNT(*) FROM chat_messages WHERE role = 'user'"
        ).fetchone()[0]
        ai_responses = connection.execute(
            "SELECT COUNT(*) FROM chat_messages WHERE role = 'assistant'"
        ).fetchone()[0]
        feedback_up = connection.execute(
            "SELECT COUNT(*) FROM feedback WHERE rating = 'up'"
        ).fetchone()[0]
        feedback_down = connection.execute(
            "SELECT COUNT(*) FROM feedback WHERE rating = 'down'"
        ).fetchone()[0]
        ready = connection.execute(
            "SELECT COUNT(*) FROM documents WHERE status = 'ready'"
        ).fetchone()[0]
        failed = connection.execute(
            "SELECT COUNT(*) FROM documents WHERE status = 'failed'"
        ).fetchone()[0]
        pending = connection.execute(
            "SELECT COUNT(*) FROM documents WHERE status = 'pending'"
        ).fetchone()[0]
        processing = connection.execute(
            "SELECT COUNT(*) FROM documents WHERE status = 'processing'"
        ).fetchone()[0]
        processing_events = connection.execute(
            """
            SELECT COUNT(*),
                COALESCE(SUM(CASE WHEN status = 'ready' THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0)
            FROM document_processing_records
            """
        ).fetchone()
    feedback_total = feedback_up + feedback_down
    return {
        "users": users,
        "active_users": active_users,
        "documents": documents,
        "documents_ready": ready,
        "documents_failed": failed,
        "documents_pending": pending,
        "documents_processing": processing,
        "conversations": conversations,
        "questions": questions,
        "ai_responses": ai_responses,
        "feedback_up": feedback_up,
        "feedback_down": feedback_down,
        "feedback_total": feedback_total,
        "feedback_positive_ratio": (
            round(feedback_up / feedback_total * 100, 1)
            if feedback_total
            else None
        ),
        "processing_records_total": processing_events[0],
        "processing_records_ready": processing_events[1],
        "processing_records_failed": processing_events[2],
    }


def admin_feedback_records(filters=None, limit=50, offset=0):
    """Return admin-only feedback rows and the total matching the same filters."""
    filters = filters or {}
    conditions = []
    parameters = []

    if filters.get("rating"):
        conditions.append("feedback.rating = ?")
        parameters.append(filters["rating"])
    if filters.get("reason"):
        conditions.append("feedback.reason = ?")
        parameters.append(filters["reason"])
    if filters.get("resolved") in ("0", "1"):
        conditions.append("feedback.resolved = ?")
        parameters.append(int(filters["resolved"]))
    if filters.get("start_date"):
        conditions.append("substr(feedback.created_at, 1, 10) >= ?")
        parameters.append(filters["start_date"])
    if filters.get("end_date"):
        conditions.append("substr(feedback.created_at, 1, 10) <= ?")
        parameters.append(filters["end_date"])
    search = filters.get("search", "").strip()
    if search:
        conditions.append(
            """
            (
                instr(lower(users.email), lower(?)) > 0
                OR instr(lower(users.display_name), lower(?)) > 0
                OR instr(lower(feedback.question), lower(?)) > 0
                OR instr(lower(feedback.answer), lower(?)) > 0
                OR instr(lower(COALESCE(feedback.comment, '')), lower(?)) > 0
                OR instr(lower(COALESCE(feedback.reason, '')), lower(?)) > 0
                OR instr(lower(replace(COALESCE(feedback.reason, ''), '_', ' ')), lower(?)) > 0
            )
            """
        )
        parameters.extend([search] * 7)

    where_clause = " WHERE " + " AND ".join(conditions) if conditions else ""
    with get_connection() as connection:
        total = connection.execute(
            """
            SELECT COUNT(*)
            FROM feedback
            JOIN users ON users.id = feedback.user_id
            """ + where_clause,
            parameters,
        ).fetchone()[0]
        query = """
            SELECT feedback.*, users.email AS user_email,
                users.display_name AS user_display_name
            FROM feedback
            JOIN users ON users.id = feedback.user_id
            """ + where_clause + " ORDER BY feedback.created_at DESC, feedback.id DESC"
        query_parameters = list(parameters)
        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            query_parameters.extend((limit, max(0, offset)))
        rows = connection.execute(query, query_parameters).fetchall()
    return {"records": [dict(row) for row in rows], "total": total}


def set_feedback_resolved(feedback_id, admin_user_id, resolved):
    """Mark or reopen one feedback record."""
    if not isinstance(resolved, bool):
        raise ValueError("Resolved state must be a boolean")
    with get_connection() as connection:
        cursor = connection.execute(
            """
            UPDATE feedback
            SET resolved = ?, resolved_at = ?, resolved_by = ?
            WHERE id = ?
            """,
            (1 if resolved else 0, utc_now() if resolved else None,
             admin_user_id if resolved else None, feedback_id),
        )
        return cursor.rowcount == 1


def admin_feedback_analytics(days=30, weeks=12):
    """Build feedback trends from stored ratings; no metrics are simulated."""
    today = datetime.now(timezone.utc).date()
    first_day = today - timedelta(days=days - 1)
    first_week = today - timedelta(days=today.weekday(), weeks=weeks - 1)
    with get_connection() as connection:
        daily_rows = connection.execute(
            """
            SELECT substr(created_at, 1, 10) AS day,
                SUM(CASE WHEN rating = 'up' THEN 1 ELSE 0 END) AS positive,
                SUM(CASE WHEN rating = 'down' THEN 1 ELSE 0 END) AS negative
            FROM feedback
            WHERE substr(created_at, 1, 10) >= ?
            GROUP BY substr(created_at, 1, 10)
            """,
            (first_day.isoformat(),),
        ).fetchall()
        reason_rows = connection.execute(
            """
            SELECT COALESCE(reason, 'not_specified') AS reason, COUNT(*) AS count
            FROM feedback
            WHERE rating = 'down'
              AND substr(created_at, 1, 10) >= ?
            GROUP BY COALESCE(reason, 'not_specified')
            ORDER BY count DESC, reason
            """,
            (first_day.isoformat(),),
        ).fetchall()
        weekly_rows = connection.execute(
            """
            SELECT created_at, rating FROM feedback
            WHERE substr(created_at, 1, 10) >= ?
            """,
            (first_week.isoformat(),),
        ).fetchall()

    daily_by_date = {
        row["day"]: {"positive": row["positive"], "negative": row["negative"]}
        for row in daily_rows
    }
    daily = []
    for day_offset in range(days):
        day = first_day + timedelta(days=day_offset)
        counts = daily_by_date.get(
            day.isoformat(), {"positive": 0, "negative": 0}
        )
        daily.append(
            {
                "date": day.isoformat(),
                "positive": counts["positive"],
                "negative": counts["negative"],
            }
        )

    weekly_by_date = {}
    for row in weekly_rows:
        message_date = datetime.fromisoformat(row["created_at"]).date()
        week_start = message_date - timedelta(days=message_date.weekday())
        bucket = weekly_by_date.setdefault(
            week_start.isoformat(), {"positive": 0, "negative": 0}
        )
        bucket["positive" if row["rating"] == "up" else "negative"] += 1
    weekly = []
    for week_offset in range(weeks):
        week_start = first_week + timedelta(weeks=week_offset)
        counts = weekly_by_date.get(
            week_start.isoformat(), {"positive": 0, "negative": 0}
        )
        total = counts["positive"] + counts["negative"]
        weekly.append(
            {
                "week": week_start.isoformat(),
                "positive": counts["positive"],
                "negative": counts["negative"],
                "positive_ratio": (
                    round(counts["positive"] / total * 100, 1) if total else None
                ),
            }
        )

    return {
        "daily": daily,
        "daily_max": max(
            (row["positive"] + row["negative"] for row in daily), default=0
        ),
        "negative_reasons": [dict(row) for row in reason_rows],
        "weekly": weekly,
    }


def add_study_set(
    user_id, title, mode, difficulty, document_ids_json, material_json
):
    """Persist generated study material for its owning user."""
    for value, label in (
        (document_ids_json, "selected documents"),
        (material_json, "study material"),
    ):
        try:
            json.loads(value)
        except (TypeError, json.JSONDecodeError) as error:
            raise ValueError("{} must be valid JSON".format(label)) from error
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO study_sets (
                user_id, title, mode, difficulty, document_ids_json,
                material_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                title,
                mode,
                difficulty,
                document_ids_json,
                material_json,
                utc_now(),
            ),
        )
        return cursor.lastrowid


def get_study_set_for_user(user_id, study_set_id):
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM study_sets WHERE id = ? AND user_id = ?",
            (study_set_id, user_id),
        ).fetchone()
    return _as_dict(row)


def list_study_sets_for_user(user_id, limit=30):
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT study_sets.*,
                (
                    SELECT score_percent FROM study_attempts
                    WHERE study_attempts.study_set_id = study_sets.id
                      AND study_attempts.user_id = study_sets.user_id
                    ORDER BY study_attempts.id DESC
                    LIMIT 1
                ) AS latest_score
            FROM study_sets
            WHERE user_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def add_study_attempt(
    user_id, study_set_id, answers_json, correct_answers, total_questions
):
    """Record a score only against a study set owned by the submitting user."""
    if not isinstance(answers_json, str):
        raise ValueError("Quiz answers must be JSON text")
    try:
        answers = json.loads(answers_json)
    except json.JSONDecodeError as error:
        raise ValueError("Quiz answers must contain valid JSON") from error
    if (
        not isinstance(answers, list)
        or isinstance(total_questions, bool)
        or not isinstance(total_questions, int)
        or total_questions < 1
        or len(answers) != total_questions
        or isinstance(correct_answers, bool)
        or not isinstance(correct_answers, int)
        or not 0 <= correct_answers <= total_questions
    ):
        raise ValueError("Quiz score data is invalid")
    with get_connection() as connection:
        owned = connection.execute(
            "SELECT id FROM study_sets WHERE id = ? AND user_id = ?",
            (study_set_id, user_id),
        ).fetchone()
        if owned is None:
            return None
        cursor = connection.execute(
            """
            INSERT INTO study_attempts (
                study_set_id, user_id, answers_json, correct_answers,
                total_questions, score_percent, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                study_set_id,
                user_id,
                answers_json,
                correct_answers,
                total_questions,
                round(correct_answers / total_questions * 100, 1),
                utc_now(),
            ),
        )
        return cursor.lastrowid


def get_study_attempt_for_user(user_id, study_set_id, attempt_id):
    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT study_attempts.*
            FROM study_attempts
            JOIN study_sets
              ON study_sets.id = study_attempts.study_set_id
             AND study_sets.user_id = study_attempts.user_id
            WHERE study_attempts.id = ?
              AND study_attempts.study_set_id = ?
              AND study_attempts.user_id = ?
            """,
            (attempt_id, study_set_id, user_id),
        ).fetchone()
    return _as_dict(row)


def list_study_attempts_for_user(user_id, study_set_id, limit=25):
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT study_attempts.*
            FROM study_attempts
            JOIN study_sets
              ON study_sets.id = study_attempts.study_set_id
             AND study_sets.user_id = study_attempts.user_id
            WHERE study_attempts.study_set_id = ?
              AND study_attempts.user_id = ?
            ORDER BY study_attempts.created_at DESC, study_attempts.id DESC
            LIMIT ?
            """,
            (study_set_id, user_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def add_research_report(user_id, report_json):
    """Save a validated, source-mapped report for later download."""
    if not isinstance(report_json, str):
        raise ValueError("Research reports must be JSON text")
    try:
        report = json.loads(report_json)
    except json.JSONDecodeError as error:
        raise ValueError("Research reports must contain valid JSON") from error
    if not isinstance(report, dict):
        raise ValueError("Research reports must be a JSON object")
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO research_reports (user_id, report_json, created_at)
            VALUES (?, ?, ?)
            """,
            (user_id, report_json, utc_now()),
        )
        return cursor.lastrowid


def get_research_report_for_user(user_id, report_id):
    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT * FROM research_reports
            WHERE id = ? AND user_id = ?
            """,
            (report_id, user_id),
        ).fetchone()
    return _as_dict(row)
