import json
import os
import sqlite3
import sys
import tempfile
from io import BytesIO
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

_TMP = tempfile.mkdtemp(prefix="docuquery-m2-")
os.environ["DATABASE_PATH"] = str(Path(_TMP) / "test.db")
os.environ["SECRET_KEY"] = "unit-test-secret-key"
os.environ["SHOW_PASSWORD_RESET_LINK"] = "1"
os.environ.pop("ADMIN_EMAIL", None)
os.environ.pop("ADMIN_PASSWORD", None)

import unittest

import config

config.USER_STORAGE_DIR = Path(_TMP) / "users"
config.DATABASE_PATH = os.environ["DATABASE_PATH"]

import db
import app as app_module
from app import app
from auth import ensure_user_storage
from pipeline import RAGResponse, SourceCitation
from reliability import ReliabilityAssessment
from werkzeug.security import check_password_hash
from pypdf import PdfWriter


def _pdf_bytes(title="Test PDF"):
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.add_metadata({"/Title": title})
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def _sample_insights(title="Test PDF", page_count=1):
    return {
        "title": title,
        "title_source": "pdf_metadata",
        "page_count": page_count,
        "metadata": {"author": "DocuQuery test"},
        "analysis_scope": "full_document",
        "summary": "The document explains a testable research method.",
        "main_topic": "Research methods",
        "key_topics": ["Research", "Methods", "Evaluation"],
        "keywords": ["research", "method", "evaluation"],
        "suggested_questions": [
            "What method does the document describe?",
            "How is the method evaluated?",
            "Which evidence supports the findings?",
            "What limitations are mentioned?",
            "How could the method be applied?",
        ],
        "recommended_actions": [
            "Review the evaluation criteria described in the document.",
            "Ask how the reported method compares with your other sources.",
        ],
    }


class AuthFlowTests(unittest.TestCase):
    def setUp(self):
        database = Path(config.DATABASE_PATH)
        if database.exists():
            database.unlink()
        db.init_db()
        app.config["TESTING"] = True
        self.client = app.test_client()

    def _token(self):
        with self.client.session_transaction() as session_data:
            return session_data["csrf_token"]

    def _register(self, email="ada@example.com", name="Ada", password="correct-horse"):
        self.client.get("/register")
        return self.client.post(
            "/register",
            data={
                "csrf_token": self._token(),
                "display_name": name,
                "email": email,
                "password": password,
                "confirm_password": password,
            },
            follow_redirects=True,
        )

    def test_registration_stores_a_hash_and_opens_the_dashboard(self):
        response = self._register()

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Hello, Ada", response.data)
        stored = db.get_user_by_email("ada@example.com")
        self.assertNotIn("correct-horse", stored["password_hash"])
        self.assertTrue(check_password_hash(stored["password_hash"], "correct-horse"))
        self.assertTrue((config.USER_STORAGE_DIR / str(stored["id"])).is_dir())

    def test_duplicate_email_is_rejected(self):
        self._register()
        self.client.post("/logout", data={"csrf_token": self._token()})
        response = self._register()

        self.assertIn(b"already exists", response.data)
        self.assertNotIn(b"Hello, Ada", response.data)

    def test_login_failure_and_success_use_one_error_message(self):
        self._register()
        self.client.post("/logout", data={"csrf_token": self._token()})
        self.client.get("/login")
        wrong = self.client.post(
            "/login",
            data={
                "csrf_token": self._token(),
                "email": "missing@example.com",
                "password": "correct-horse",
                "next": "/dashboard",
            },
        )
        self.assertIn(b"Invalid email or password.", wrong.data)

        success = self.client.post(
            "/login",
            data={
                "csrf_token": self._token(),
                "email": "ada@example.com",
                "password": "correct-horse",
                "next": "/dashboard",
            },
            follow_redirects=True,
        )
        self.assertIn(b"Hello, Ada", success.data)

    def test_open_redirect_is_ignored(self):
        self._register()
        self.client.post("/logout", data={"csrf_token": self._token()})
        for target in (
            "//evil.example/phish",
            "/\\evil.example/phish",
            "///evil.example/phish",
            "https://evil.example/phish",
        ):
            self.client.get("/login")
            response = self.client.post(
                "/login",
                data={
                    "csrf_token": self._token(),
                    "email": "ada@example.com",
                    "password": "correct-horse",
                    "next": target,
                },
                follow_redirects=False,
            )
            self.assertEqual(response.status_code, 302)
            self.assertTrue(response.headers["Location"].endswith("/dashboard"))
            self.client.post("/logout", data={"csrf_token": self._token()})

    def test_auth_responses_include_security_and_cache_headers(self):
        response = self.client.get("/login")

        self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(response.headers["X-Frame-Options"], "DENY")
        self.assertEqual(response.headers["Referrer-Policy"], "no-referrer")
        self.assertIn("no-store", response.headers["Cache-Control"])
        secure_response = self.client.get("/login", base_url="https://localhost")
        self.assertEqual(
            secure_response.headers["Strict-Transport-Security"], "max-age=31536000"
        )

    def test_oversized_login_credentials_are_rejected_before_password_hash_check(self):
        self._register()
        self.client.post("/logout", data={"csrf_token": self._token()})
        self.client.get("/login")

        with patch("auth.check_password_hash") as check_password:
            response = self.client.post(
                "/login",
                data={
                    "csrf_token": self._token(),
                    "email": "ada@example.com",
                    "password": "x" * 129,
                },
            )

        self.assertIn(b"Invalid email or password.", response.data)
        check_password.assert_not_called()

    def test_missing_csrf_token_is_rejected(self):
        response = self.client.post(
            "/login",
            data={"email": "ada@example.com", "password": "correct-horse"},
        )
        self.assertEqual(response.status_code, 400)

    def test_session_cookie_secure_flag_can_be_enabled(self):
        original_value = app.config["SESSION_COOKIE_SECURE"]
        try:
            app.config["SESSION_COOKIE_SECURE"] = True
            response = self.client.get("/login")
            self.assertIn("Secure", response.headers["Set-Cookie"])
        finally:
            app.config["SESSION_COOKIE_SECURE"] = original_value

    def test_questions_require_login(self):
        response = self.client.get("/", follow_redirects=False)
        self.assertEqual(response.status_code, 302)
        self.assertIn("/login", response.headers["Location"])

    def test_chat_composer_hides_generation_and_search_scope_controls(self):
        self._register()

        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        for label in (
            b"Model \xc2\xb7 Groq",
            b"Temperature",
            b"Maximum output tokens",
            b"Use Groq streaming generation",
            b"Search scope",
        ):
            self.assertNotIn(label, response.data)
        self.assertIn(b'name="question"', response.data)
        self.assertIn(b'aria-label="Add documents to chat"', response.data)
        self.assertIn(b'id="attachment-picker"', response.data)
        self.assertIn(b'sidebar-profile', response.data)
        self.assertIn(b"profile-avatar", response.data)
        self.assertIn(b">Free<", response.data)

    def test_research_studio_requires_login(self):
        response = self.client.get("/research", follow_redirects=False)

        self.assertEqual(response.status_code, 302)
        self.assertIn("/login", response.headers["Location"])

    def test_answer_page_displays_only_returned_source_citations(self):
        self._register()
        response_data = RAGResponse(
            "The document answers this [S1].",
            [
                SourceCitation(
                    reference="S1",
                    document_name="guide.txt",
                    document_id=1,
                    page_number=None,
                    snippet="A real retrieved excerpt.",
                    chunk_reference="doc-1-chunk-0001",
                    retrieval_score=0.82,
                )
            ],
            ReliabilityAssessment(
                score=87,
                label="High",
                retrieval_relevance=1.0,
                source_coverage=1.0,
                answer_grounding=0.9,
                evidence_consistency=0.8,
                supporting_chunk_count=1,
                supporting_document_count=1,
            ),
            retrieved_chunk_count=1,
            retrieval_trace={
                "original_query": "What does my guide say?",
                "rewritten_query": "What does my guide say?",
                "method": "hybrid_bm25_reciprocal_rank_fusion",
                "rerank_method": "reciprocal_rank_fusion",
                "candidate_k": 20,
                "candidate_count": 1,
                "semantic_candidate_count": 1,
                "keyword_candidate_count": 1,
                "reranked_results": [
                    {
                        "reference": "S1",
                        "document_name": "guide.txt",
                        "document_id": 1,
                        "page_number": None,
                        "chunk_reference": "doc-1-chunk-0001",
                        "semantic_score": 0.82,
                        "keyword_score": 1.4,
                        "rerank_score": 0.032,
                        "semantic_rank": 1,
                        "keyword_rank": 1,
                        "snippet": "A real retrieved excerpt.",
                    }
                ],
                "final_context": "[S1: guide.txt; chunk doc-1-chunk-0001]\nA real retrieved excerpt.",
            },
            generation_metadata={
                "provider": "Groq",
                "model": config.GROQ_MODEL,
                "temperature": 0.3,
                "max_output_tokens": 512,
                "streaming": True,
                "response_time_ms": 750.0,
                "input_tokens": 80,
                "output_tokens": 24,
                "total_tokens": 104,
                "tokens_per_second": 32.0,
            },
        )
        with patch("app.get_rag") as get_rag:
            get_rag.return_value.ask.return_value = response_data
            response = self.client.post(
                "/",
                data={
                    "csrf_token": self._token(),
                    "question": "What does my guide say?",
                    "model_name": config.GROQ_MODEL,
                    "temperature": "0.3",
                    "max_output_tokens": "512",
                    "streaming": "1",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"guide.txt", response.data)
        self.assertIn(b"A real retrieved excerpt.", response.data)
        self.assertIn(b"doc-1-chunk-0001", response.data)
        self.assertIn(b"0.8200", response.data)
        self.assertIn(b"not answer confidence", response.data)
        self.assertIn(b"Reliability estimate", response.data)
        self.assertIn(b"Retrieval debugging", response.data)
        self.assertIn(b"Context-augmented query", response.data)
        self.assertIn(b"BM25 1.4000", response.data)
        self.assertIn(b"Final context sent to the model", response.data)
        self.assertIn(b"Generation details", response.data)
        self.assertIn(b"Groq streaming API", response.data)
        self.assertIn(b"80 input / 24 output / 104 total", response.data)
        self.assertIn(b"32.0 output tokens/s", response.data)
        self.assertIn(b"87/100", response.data)
        self.assertIn(b"Evidence consistency", response.data)
        self.assertIn(b"80%", response.data)
        self.assertIn(b"Supporting chunks", response.data)
        self.assertIn(b"Supporting documents", response.data)
        self.assertIn(b"not a calibrated probability", response.data)
        self.assertIn(b"Was this answer helpful?", response.data)

        user = db.get_user_by_email("ada@example.com")
        conversations = db.list_conversations_for_user(user["id"])
        self.assertEqual(len(conversations), 1)
        messages = db.list_messages_for_user(user["id"], conversations[0]["id"])
        self.assertEqual([message["role"] for message in messages], ["user", "assistant"])
        self.assertEqual(messages[0]["content"], "What does my guide say?")
        self.assertEqual(messages[1]["content"], "The document answers this [S1].")
        saved_reliability = json.loads(messages[1]["confidence_json"])
        self.assertEqual(
            saved_reliability["retrieval_trace"]["final_context"],
            "[S1: guide.txt; chunk doc-1-chunk-0001]\nA real retrieved excerpt.",
        )
        self.assertEqual(
            saved_reliability["generation_metadata"]["model"],
            config.GROQ_MODEL,
        )
        get_rag.assert_called_once_with(
            user["id"],
            model_name=config.GROQ_MODEL,
            temperature=0.3,
            max_output_tokens=512,
            streaming=True,
        )

    def test_chat_rejects_unconfigured_models_before_creating_a_conversation(self):
        self._register()

        with patch("app.get_rag") as get_rag:
            response = self.client.post(
                "/",
                data={
                    "csrf_token": self._token(),
                    "question": "Use a model that is not configured.",
                    "model_name": "not-configured",
                    "temperature": "0",
                    "max_output_tokens": "512",
                },
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            db.list_conversations_for_user(
                db.get_user_by_email("ada@example.com")["id"]
            ),
            [],
        )
        get_rag.assert_not_called()

    def test_chat_loads_history_and_passes_follow_up_context_to_rag(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        conversation_id = db.create_conversation(user["id"], "Research notes")
        db.add_message(user["id"], conversation_id, "user", "What does the report say?")
        db.add_message(
            user["id"], conversation_id, "assistant", "It says revenue increased."
        )
        prior_messages = db.list_messages_for_user(user["id"], conversation_id)

        history = self.client.get("/?conversation_id={}".format(conversation_id))
        self.assertEqual(history.status_code, 200)
        self.assertIn(b"Research notes", history.data)
        self.assertIn(b"What does the report say?", history.data)
        self.assertIn(b"It says revenue increased.", history.data)
        self.assertIn(b"Regenerate", history.data)

        follow_up = RAGResponse(
            "The report also notes higher demand.",
            [],
            ReliabilityAssessment(
                score=0,
                label="Low",
                retrieval_relevance=0.0,
                source_coverage=0.0,
                answer_grounding=0.0,
            ),
            retrieved_chunk_count=0,
        )
        with patch("app.get_rag") as get_rag:
            get_rag.return_value.ask.return_value = follow_up
            response = self.client.post(
                "/",
                data={
                    "csrf_token": self._token(),
                    "conversation_id": str(conversation_id),
                    "question": "What about demand?",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"The report also notes higher demand.", response.data)
        get_rag.return_value.ask.assert_called_once_with(
            "What about demand?", prior_messages
        )

    def test_chat_search_matches_titles_and_message_content_per_user(self):
        self._register()
        ada = db.get_user_by_email("ada@example.com")
        report_id = db.create_conversation(ada["id"], "Quarterly review")
        db.add_message(ada["id"], report_id, "user", "How did revenue change?")
        db.add_message(ada["id"], report_id, "assistant", "Revenue grew steadily.")
        unrelated_id = db.create_conversation(ada["id"], "Travel notes")
        db.add_message(ada["id"], unrelated_id, "user", "Plan a weekend trip.")

        by_title = self.client.get("/?q=quarterly")
        by_message = self.client.get("/?q=revenue+grew")
        no_match = self.client.get("/?q=not+present")

        self.assertIn(b"Quarterly review", by_title.data)
        self.assertNotIn(b"Travel notes", by_title.data)
        self.assertIn(b"Quarterly review", by_message.data)
        self.assertNotIn(b"Travel notes", by_message.data)
        self.assertIn(b"No matching conversations", no_match.data)

        self.client.post("/logout", data={"csrf_token": self._token()})
        self._register("grace@example.com", "Grace")
        db.create_conversation(
            db.get_user_by_email("grace@example.com")["id"],
            "Grace's quarterly notes",
        )
        other_user_search = self.client.get("/?q=quarterly")
        self.assertIn(b"Grace&#39;s quarterly notes", other_user_search.data)
        self.assertNotIn(b"Quarterly review", other_user_search.data)

    def test_editing_a_question_replaces_its_turn_and_truncates_later_turns(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        conversation_id = db.create_conversation(user["id"], "First question")
        db.add_message(user["id"], conversation_id, "user", "First question")
        db.add_message(
            user["id"], conversation_id, "assistant", "First answer."
        )
        original_question_id = db.add_message(
            user["id"], conversation_id, "user", "Old middle question"
        )
        db.add_message(user["id"], conversation_id, "assistant", "Old middle answer.")
        db.add_message(user["id"], conversation_id, "user", "A later question")
        db.add_message(user["id"], conversation_id, "assistant", "A later answer.")
        prior_messages = db.list_messages_for_user(user["id"], conversation_id)
        edited_response = RAGResponse(
            "The revised answer is grounded [S1].",
            [],
            ReliabilityAssessment(
                score=0,
                label="Low",
                retrieval_relevance=0.0,
                source_coverage=0.0,
                answer_grounding=0.0,
            ),
            retrieved_chunk_count=0,
        )

        with patch("app.get_rag") as get_rag:
            get_rag.return_value.ask.return_value = edited_response
            response = self.client.post(
                "/",
                data={
                    "csrf_token": self._token(),
                    "conversation_id": str(conversation_id),
                    "edit_message_id": str(original_question_id),
                    "question": "Revised question",
                },
            )

        self.assertEqual(response.status_code, 200)
        get_rag.return_value.ask.assert_called_once_with(
            "Revised question", prior_messages[:2]
        )
        messages = db.list_messages_for_user(user["id"], conversation_id)
        self.assertEqual(
            [message["role"] for message in messages],
            ["user", "assistant", "user", "assistant"],
        )
        self.assertEqual(messages[2]["content"], "Revised question")
        self.assertEqual(messages[3]["content"], edited_response.answer)
        self.assertEqual(
            db.get_conversation_for_user(user["id"], conversation_id)["title"],
            "First question",
        )

    def test_chat_selection_is_owner_checked_and_filters_rag_to_selected_documents(self):
        self._register()
        ada = db.get_user_by_email("ada@example.com")
        self.client.post("/logout", data={"csrf_token": self._token()})
        self._register("grace@example.com", "Grace")
        grace = db.get_user_by_email("grace@example.com")
        private_document_id = db.create_document_record(
            ada["id"], "private.txt", "private.txt", "txt", 12, "ada-file"
        )
        db.update_document_status(ada["id"], private_document_id, "ready")
        grace_document_id = db.create_document_record(
            grace["id"], "grace.txt", "grace.txt", "txt", 12, "grace-file"
        )
        db.update_document_status(grace["id"], grace_document_id, "ready")

        denied = self.client.post(
            "/",
            data={
                "csrf_token": self._token(),
                "document_ids": str(private_document_id),
                "question": "Search a different user's file",
            },
        )
        self.assertEqual(denied.status_code, 404)

        conversation_id = db.create_conversation(grace["id"], "Research")
        answer = RAGResponse(
            "The selected source contains the answer [S1].",
            [],
            ReliabilityAssessment(
                score=0,
                label="Low",
                retrieval_relevance=0.0,
                source_coverage=0.0,
                answer_grounding=0.0,
            ),
            retrieved_chunk_count=0,
        )
        with patch("app.get_rag") as get_rag:
            get_rag.return_value.ask.return_value = answer
            accepted = self.client.post(
                "/",
                data={
                    "csrf_token": self._token(),
                    "conversation_id": str(conversation_id),
                    "document_ids": str(grace_document_id),
                    "question": "Search only this file",
                },
            )

        self.assertEqual(accepted.status_code, 200)
        get_rag.return_value.ask.assert_called_once_with(
            "Search only this file", [], [grace_document_id]
        )
        stored = db.get_conversation_for_user(grace["id"], conversation_id)
        self.assertEqual(
            json.loads(stored["selected_document_ids_json"]),
            [grace_document_id],
        )
        history = self.client.get("/?conversation_id={}".format(conversation_id))
        self.assertIn(
            'name="document_ids"'.encode(),
            history.data,
        )
        self.assertIn(
            'id="chat-document-{}"'.format(grace_document_id).encode(),
            history.data,
        )
        self.assertIn(
            'value="{}"'.format(grace_document_id).encode(),
            history.data,
        )
        self.assertIn(b"checked", history.data)

    def test_chat_suggests_questions_from_the_selected_document_insights(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        selected_id = db.create_document_record(
            user["id"], "selected.pdf", "selected.pdf", "pdf", 12, "selected-hash"
        )
        other_id = db.create_document_record(
            user["id"], "other.pdf", "other.pdf", "pdf", 12, "other-hash"
        )
        for document_id in (selected_id, other_id):
            db.update_document_status(user["id"], document_id, "ready")
        selected_insights = _sample_insights("Selected")
        selected_insights["suggested_questions"] = [
            "What does the selected study conclude?"
        ]
        other_insights = _sample_insights("Other")
        other_insights["suggested_questions"] = [
            "What does the other study conclude?"
        ]
        db.update_document_analysis(
            user["id"],
            selected_id,
            "ready",
            page_count=1,
            insights_json=json.dumps(selected_insights),
        )
        db.update_document_analysis(
            user["id"],
            other_id,
            "ready",
            page_count=1,
            insights_json=json.dumps(other_insights),
        )
        conversation_id = db.create_conversation(user["id"], "Selected study")
        db.update_conversation_document_selection(
            user["id"], conversation_id, [selected_id]
        )
        db.add_message(user["id"], conversation_id, "user", "Summarize this study.")
        db.add_message(user["id"], conversation_id, "assistant", "A summary.")

        response = self.client.get(
            "/?conversation_id={}".format(conversation_id)
        )

        self.assertIn(b"What does the selected study conclude?", response.data)
        self.assertNotIn(b"What does the other study conclude?", response.data)

    def test_chat_rename_clear_and_delete_are_owner_scoped(self):
        self._register()
        ada = db.get_user_by_email("ada@example.com")
        conversation_id = db.create_conversation(ada["id"], "Initial title")
        db.add_message(ada["id"], conversation_id, "user", "Question")
        db.add_message(ada["id"], conversation_id, "assistant", "Answer")

        renamed = self.client.post(
            "/chat/{}/rename".format(conversation_id),
            data={"csrf_token": self._token(), "title": "Updated title"},
        )
        self.assertEqual(renamed.status_code, 302)
        self.assertEqual(
            db.get_conversation_for_user(ada["id"], conversation_id)["title"],
            "Updated title",
        )

        self.client.post("/logout", data={"csrf_token": self._token()})
        self._register("grace@example.com", "Grace")
        for action in ("rename", "clear", "delete"):
            payload = {"csrf_token": self._token()}
            if action == "rename":
                payload["title"] = "Stolen title"
            response = self.client.post(
                "/chat/{}/{}".format(conversation_id, action), data=payload
            )
            self.assertEqual(response.status_code, 404)

        self.client.post("/logout", data={"csrf_token": self._token()})
        self.client.get("/login")
        self.client.post(
            "/login",
            data={
                "csrf_token": self._token(),
                "email": "ada@example.com",
                "password": "correct-horse",
            },
        )
        cleared = self.client.post(
            "/chat/{}/clear".format(conversation_id),
            data={"csrf_token": self._token()},
        )
        self.assertEqual(cleared.status_code, 302)
        self.assertEqual(db.list_messages_for_user(ada["id"], conversation_id), [])
        self.assertEqual(
            db.get_conversation_for_user(ada["id"], conversation_id)["title"],
            "New chat",
        )
        deleted = self.client.post(
            "/chat/{}/delete".format(conversation_id),
            data={"csrf_token": self._token()},
        )
        self.assertEqual(deleted.status_code, 302)
        self.assertIsNone(db.get_conversation_for_user(ada["id"], conversation_id))

    def test_regenerate_appends_a_new_answer_using_the_original_question(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        conversation_id = db.create_conversation(user["id"], "Research notes")
        db.add_message(user["id"], conversation_id, "user", "Summarize the report.")
        original_answer_id = db.add_message(
            user["id"], conversation_id, "assistant", "The report is positive."
        )
        regenerated = RAGResponse(
            "The report highlights increasing demand [S1].",
            [
                SourceCitation(
                    reference="S1",
                    document_name="report.txt",
                    document_id=5,
                    page_number=None,
                    snippet="Demand increased this year.",
                    chunk_reference="report-chunk-1",
                    retrieval_score=0.8,
                )
            ],
            ReliabilityAssessment(
                score=80,
                label="High",
                retrieval_relevance=1.0,
                source_coverage=1.0,
                answer_grounding=0.8,
            ),
            retrieved_chunk_count=1,
        )
        with patch("app.get_rag") as get_rag:
            get_rag.return_value.ask.return_value = regenerated
            response = self.client.post(
                "/chat/{}/regenerate/{}".format(
                    conversation_id, original_answer_id
                ),
                data={"csrf_token": self._token()},
            )

        self.assertEqual(response.status_code, 302)
        get_rag.return_value.ask.assert_called_once()
        self.assertEqual(
            get_rag.return_value.ask.call_args.args[0], "Summarize the report."
        )
        messages = db.list_messages_for_user(user["id"], conversation_id)
        self.assertEqual([message["role"] for message in messages], [
            "user", "assistant", "user", "assistant"
        ])
        self.assertEqual(messages[-1]["content"], regenerated.answer)

    def test_password_reset_works_once(self):
        self._register()
        self.client.post("/logout", data={"csrf_token": self._token()})
        self.client.get("/forgot-password")
        issued = self.client.post(
            "/forgot-password",
            data={"csrf_token": self._token(), "email": "ada@example.com"},
        )
        self.assertIn(b"/reset-password/", issued.data)

        unknown = self.client.post(
            "/forgot-password",
            data={"csrf_token": self._token(), "email": "nobody@example.com"},
        )
        self.assertNotIn(b"/reset-password/", unknown.data)
        self.assertIn(b"If an account exists", unknown.data)

        link = issued.data.split(b"/reset-password/", 1)[1].split(b'"', 1)[0].decode()
        self.client.get("/reset-password/" + link)
        updated = self.client.post(
            "/reset-password/" + link,
            data={
                "csrf_token": self._token(),
                "password": "new-password",
                "confirm_password": "new-password",
            },
            follow_redirects=True,
        )
        self.assertIn(b"Password updated", updated.data)

        reused = self.client.post(
            "/reset-password/" + link,
            data={
                "csrf_token": self._token(),
                "password": "another-password",
                "confirm_password": "another-password",
            },
        )
        self.assertIn(b"invalid or has expired", reused.data)

        self.client.get("/login")
        logged_in = self.client.post(
            "/login",
            data={
                "csrf_token": self._token(),
                "email": "ada@example.com",
                "password": "new-password",
                "next": "/dashboard",
            },
            follow_redirects=True,
        )
        self.assertIn(b"Hello, Ada", logged_in.data)

    def test_password_reset_link_is_hidden_when_local_display_is_disabled(self):
        self._register()
        self.client.post("/logout", data={"csrf_token": self._token()})
        self.client.get("/forgot-password")
        original_setting = config.SHOW_PASSWORD_RESET_LINK
        config.SHOW_PASSWORD_RESET_LINK = False
        try:
            response = self.client.post(
                "/forgot-password",
                data={"csrf_token": self._token(), "email": "ada@example.com"},
            )
        finally:
            config.SHOW_PASSWORD_RESET_LINK = original_setting

        self.assertNotIn(b"/reset-password/", response.data)
        self.assertIn(b"email delivery is configured", response.data)

    def test_requesting_a_new_reset_link_invalidates_the_previous_link(self):
        self._register()
        self.client.post("/logout", data={"csrf_token": self._token()})
        self.client.get("/forgot-password")
        first = self.client.post(
            "/forgot-password",
            data={"csrf_token": self._token(), "email": "ada@example.com"},
        )
        first_token = first.data.split(b"/reset-password/", 1)[1].split(b'"', 1)[0].decode()
        second = self.client.post(
            "/forgot-password",
            data={"csrf_token": self._token(), "email": "ada@example.com"},
        )
        second_token = second.data.split(b"/reset-password/", 1)[1].split(b'"', 1)[0].decode()

        rejected = self.client.post(
            "/reset-password/" + first_token,
            data={
                "csrf_token": self._token(),
                "password": "new-password",
                "confirm_password": "new-password",
            },
        )

        self.assertIn(b"invalid or has expired", rejected.data)
        self.assertNotEqual(first_token, second_token)

    def test_user_cannot_read_another_users_document(self):
        self._register("ada@example.com", "Ada")
        ada = db.get_user_by_email("ada@example.com")
        self.client.post("/logout", data={"csrf_token": self._token()})
        self._register("grace@example.com", "Grace")
        grace = db.get_user_by_email("grace@example.com")

        document_id = db.create_document_record(
            ada["id"], "notes.pdf", "notes.pdf", "pdf", 12, "same-hash"
        )
        self.assertIsNone(db.get_document_for_user(grace["id"], document_id))
        self.assertEqual(
            db.get_document_for_user(ada["id"], document_id)["original_name"],
            "notes.pdf",
        )
        self.assertIsNone(
            db.create_document_record(
                ada["id"], "notes-copy.pdf", "notes-copy.pdf", "pdf", 12, "same-hash"
            )
        )
        self.assertIsNotNone(
            db.create_document_record(
                grace["id"], "notes.pdf", "notes.pdf", "pdf", 12, "same-hash"
            )
        )

    def test_admin_route_is_role_protected(self):
        self._register()
        denied = self.client.get("/admin")
        self.assertEqual(denied.status_code, 403)

        user = db.get_user_by_email("ada@example.com")
        db.set_user_role(user["id"], "admin")
        allowed = self.client.get("/admin")
        self.assertEqual(allowed.status_code, 200)
        self.assertIn(b"Registered users", allowed.data)

    def test_feedback_submission_uses_owned_stored_question_and_answer(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        conversation_id = db.create_conversation(user["id"], "Document question")
        db.add_message(user["id"], conversation_id, "user", "What does the report say?")
        answer_id = db.add_message(
            user["id"], conversation_id, "assistant", "The report says revenue increased."
        )

        response = self.client.post(
            "/feedback",
            data={
                "csrf_token": self._token(),
                "message_id": str(answer_id),
                "rating": "up",
                "comment": "Clear and useful.",
            },
            headers={"Accept": "application/json"},
        )

        self.assertEqual(response.status_code, 201)
        self.assertIn(b"feedback has been saved", response.data)
        with db.get_connection() as connection:
            feedback = connection.execute(
                "SELECT * FROM feedback WHERE message_id = ?", (answer_id,)
            ).fetchone()
        self.assertEqual(feedback["user_id"], user["id"])
        self.assertEqual(feedback["conversation_id"], conversation_id)
        self.assertEqual(feedback["question"], "What does the report say?")
        self.assertEqual(feedback["answer"], "The report says revenue increased.")
        self.assertEqual(feedback["rating"], "up")
        self.assertEqual(feedback["comment"], "Clear and useful.")
        duplicate = self.client.post(
            "/feedback",
            data={
                "csrf_token": self._token(),
                "message_id": str(answer_id),
                "rating": "down",
            },
            headers={"Accept": "application/json"},
        )
        self.assertEqual(duplicate.status_code, 409)

    def test_feedback_rejects_bad_ratings_and_other_users_messages(self):
        self._register()
        ada = db.get_user_by_email("ada@example.com")
        conversation_id = db.create_conversation(ada["id"], "Document question")
        db.add_message(ada["id"], conversation_id, "user", "Question")
        answer_id = db.add_message(ada["id"], conversation_id, "assistant", "Answer")

        invalid = self.client.post(
            "/feedback",
            data={
                "csrf_token": self._token(),
                "message_id": str(answer_id),
                "rating": "neutral",
            },
            headers={"Accept": "application/json"},
        )
        self.assertEqual(invalid.status_code, 400)

        self.client.post("/logout", data={"csrf_token": self._token()})
        self._register("grace@example.com", "Grace")
        forbidden = self.client.post(
            "/feedback",
            data={
                "csrf_token": self._token(),
                "message_id": str(answer_id),
                "rating": "down",
            },
            headers={"Accept": "application/json"},
        )
        self.assertEqual(forbidden.status_code, 404)

    def test_admin_displays_positive_and_negative_feedback_ratio(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        db.add_feedback(user["id"], "Q1", "A1", "up")
        db.add_feedback(
            user["id"], "Q2", "A2", "down", reason="incorrect_answer"
        )
        for index, status in enumerate(("pending", "processing", "ready", "failed")):
            document_id = db.create_document_record(
                user["id"],
                "document-{}.txt".format(index),
                "document-{}.txt".format(index),
                "txt",
                12,
                "hash-{}".format(index),
            )
            db.update_document_status(user["id"], document_id, status)
            if status in ("ready", "failed"):
                db.add_processing_record(
                    user["id"], document_id, "index", status
                )
        conversation_id = db.create_conversation(user["id"], "Analytics test")
        db.add_message(user["id"], conversation_id, "user", "Question for analytics")
        db.set_user_role(user["id"], "admin")

        response = self.client.get("/admin")
        counts = db.admin_counts()

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Positive", response.data)
        self.assertIn(b"Negative", response.data)
        self.assertIn(b"50.0%", response.data)
        self.assertIn(b"2 total responses", response.data)
        self.assertIn(b"Questions asked", response.data)
        self.assertIn(b"Document processing", response.data)
        self.assertIn(b"Processing", response.data)
        self.assertIn(b"Processing events recorded: 2", response.data)
        self.assertIn(b"AI responses", response.data)
        self.assertIn(b"Active users", response.data)
        self.assertEqual(counts["users"], 1)
        self.assertEqual(counts["active_users"], 1)
        self.assertEqual(counts["documents"], 4)
        self.assertEqual(counts["documents_pending"], 1)
        self.assertEqual(counts["documents_processing"], 1)
        self.assertEqual(counts["documents_ready"], 1)
        self.assertEqual(counts["documents_failed"], 1)
        self.assertEqual(counts["conversations"], 1)
        self.assertEqual(counts["questions"], 1)
        self.assertEqual(counts["ai_responses"], 0)

    def test_negative_feedback_requires_category_and_saves_source_snapshot(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        conversation_id = db.create_conversation(user["id"], "Source feedback")
        db.add_message(user["id"], conversation_id, "user", "What does the report say?")
        sources = [
            {
                "reference": "S1",
                "document_name": "report.pdf",
                "document_id": 4,
                "page_number": 2,
                "snippet": "Revenue increased by 10%.",
                "chunk_reference": "doc-4-chunk-0002",
                "retrieval_score": 0.81,
            }
        ]
        answer_id = db.add_message(
            user["id"],
            conversation_id,
            "assistant",
            "Revenue increased.",
            sources_json=json.dumps(sources),
        )
        base_data = {
            "csrf_token": self._token(),
            "message_id": str(answer_id),
            "rating": "down",
            "comment": "The source does not support the answer.",
        }

        missing_reason = self.client.post(
            "/feedback", data=base_data, headers={"Accept": "application/json"}
        )
        self.assertEqual(missing_reason.status_code, 400)

        saved = self.client.post(
            "/feedback",
            data={**base_data, "reason": "incorrect_source"},
            headers={"Accept": "application/json"},
        )
        self.assertEqual(saved.status_code, 201)
        with db.get_connection() as connection:
            feedback = connection.execute(
                "SELECT * FROM feedback WHERE message_id = ?", (answer_id,)
            ).fetchone()
        self.assertEqual(feedback["reason"], "incorrect_source")
        self.assertEqual(feedback["comment"], "The source does not support the answer.")
        self.assertEqual(json.loads(feedback["sources_json"]), sources)

    def test_admin_feedback_management_filters_and_exports_records(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        db.add_feedback(
            user["id"],
            "=SUM(1,1)",
            "The answer is two.",
            "down",
            comment="Please check the citation.",
            reason="incorrect_source",
            sources_json=json.dumps(
                [
                    {
                        "reference": "S1",
                        "document_name": "report.pdf",
                        "page_number": 3,
                        "snippet": "The cited excerpt.",
                    }
                ]
            ),
        )
        db.add_feedback(user["id"], "Another question", "Another answer", "up")

        self.assertEqual(self.client.get("/admin/feedback").status_code, 403)
        self.assertEqual(
            self.client.get("/admin/feedback/export.csv").status_code, 403
        )
        db.set_user_role(user["id"], "admin")
        response = self.client.get(
            "/admin/feedback?rating=down&reason=incorrect_source&q=SUM"
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Feedback management", response.data)
        self.assertIn(b"Please check the citation.", response.data)
        self.assertIn(b"The cited excerpt.", response.data)
        self.assertIn(b"1 matching record", response.data)
        self.assertNotIn(b"Another question", response.data)

        export = self.client.get(
            "/admin/feedback/export.csv?rating=down&reason=incorrect_source"
        )
        self.assertEqual(export.status_code, 200)
        self.assertIn("text/csv", export.content_type)
        csv_text = export.get_data(as_text=True)
        self.assertIn("'=SUM(1,1)", csv_text)
        self.assertIn("report.pdf", csv_text)
        self.assertIn("incorrect_source", csv_text)

    def test_admin_can_resolve_and_reopen_feedback(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        db.set_user_role(user["id"], "admin")
        feedback_id = db.add_feedback(
            user["id"], "Question", "Answer", "down", reason="incorrect_answer"
        )

        resolve = self.client.post(
            "/admin/feedback/{}/resolve".format(feedback_id),
            data={"csrf_token": self._token(), "resolved": "1"},
        )
        self.assertEqual(resolve.status_code, 302)

        with db.get_connection() as connection:
            record = connection.execute(
                "SELECT resolved, resolved_at, resolved_by FROM feedback WHERE id = ?",
                (feedback_id,),
            ).fetchone()
        self.assertEqual(record["resolved"], 1)
        self.assertIsNotNone(record["resolved_at"])
        self.assertEqual(record["resolved_by"], user["id"])

        reopen = self.client.post(
            "/admin/feedback/{}/resolve".format(feedback_id),
            data={"csrf_token": self._token(), "resolved": "0"},
        )
        self.assertEqual(reopen.status_code, 302)
        response = self.client.get("/admin/feedback?resolved=0")
        self.assertIn(b"Unresolved", response.data)

    def test_existing_database_is_migrated_for_indexed_chunk_counts(self):
        with tempfile.TemporaryDirectory(prefix="docuquery-legacy-db-") as folder:
            database_path = Path(folder) / "legacy.db"
            legacy_schema = db.SCHEMA
            for column_definition in (
                "    indexed_chunks INTEGER NOT NULL DEFAULT 0,\n",
                "    page_count INTEGER,\n",
                "    insights_json TEXT,\n",
                "    analysis_status TEXT NOT NULL DEFAULT 'not_started'\n"
                "        CHECK (analysis_status IN ('not_started', 'processing', 'ready', 'failed')),\n",
                "    analysis_error TEXT,\n",
                "    selected_document_ids_json TEXT NOT NULL DEFAULT '[]',\n",
                "    reason TEXT,\n",
                "    sources_json TEXT NOT NULL DEFAULT '[]',\n",
            ):
                legacy_schema = legacy_schema.replace(column_definition, "")
            connection = sqlite3.connect(database_path)
            connection.executescript(legacy_schema)
            connection.close()

            with patch.object(config, "DATABASE_PATH", str(database_path)):
                db.init_db()
                with db.get_connection() as connection:
                    columns = {
                        row["name"]
                        for row in connection.execute("PRAGMA table_info(documents)")
                    }
                    conversation_columns = {
                        row["name"]
                        for row in connection.execute(
                            "PRAGMA table_info(conversations)"
                        )
                    }
                    feedback_columns = {
                        row["name"]
                        for row in connection.execute(
                            "PRAGMA table_info(feedback)"
                        )
                    }

        self.assertTrue(
            {
                "indexed_chunks",
                "page_count",
                "insights_json",
                "analysis_status",
                "analysis_error",
            }.issubset(columns)
        )
        self.assertIn("selected_document_ids_json", conversation_columns)
        self.assertIn("reason", feedback_columns)
        self.assertIn("sources_json", feedback_columns)

    def test_chat_and_feedback_records_stay_with_their_owner(self):
        self._register("ada@example.com", "Ada")
        ada = db.get_user_by_email("ada@example.com")
        self.client.post("/logout", data={"csrf_token": self._token()})
        self._register("grace@example.com", "Grace")
        grace = db.get_user_by_email("grace@example.com")

        conversation_id = db.create_conversation(ada["id"], "Transformer notes")
        message_id = db.add_message(ada["id"], conversation_id, "user", "What is attention?")
        self.assertIsNone(db.get_conversation_for_user(grace["id"], conversation_id))
        self.assertIsNone(db.list_messages_for_user(grace["id"], conversation_id))
        self.assertIsNone(db.add_message(grace["id"], conversation_id, "user", "stolen"))
        self.assertIsNone(
            db.add_feedback(
                grace["id"],
                "What is attention?",
                "An answer",
                "down",
                message_id=message_id,
            )
        )
        self.assertIsNotNone(
            db.add_feedback(ada["id"], "What is attention?", "An answer", "up", message_id=message_id)
        )

        document_id = db.create_document_record(
            ada["id"], "paper.pdf", "paper.pdf", "pdf", 20, "paper-hash"
        )
        self.assertIsNone(db.add_processing_record(grace["id"], document_id, "embed", "failed"))
        self.assertIsNotNone(db.add_processing_record(ada["id"], document_id, "embed", "ready"))
        self.assertEqual(len(db.list_processing_records(ada["id"], document_id)), 1)
        self.assertIsNone(db.list_processing_records(grace["id"], document_id))

    def test_storage_helper_rejects_path_tricks(self):
        with self.assertRaises(ValueError):
            ensure_user_storage("../2")
        with self.assertRaises(ValueError):
            ensure_user_storage(0)

    def test_upload_indexes_and_lists_owned_document_and_rejects_duplicate(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        upload_data = {
            "csrf_token": self._token(),
            "files": (BytesIO(b"private notes"), "notes.txt"),
        }
        with patch("app.process_document", return_value=2) as process_document, patch(
            "app.get_user_vectorstore", return_value=object()
        ):
            uploaded = self.client.post(
                "/documents/upload",
                data=upload_data,
                headers={"Accept": "application/json"},
            )
            duplicate = self.client.post(
                "/documents/upload",
                data={
                    "csrf_token": self._token(),
                    "files": (BytesIO(b"private notes"), "copy.txt"),
                },
                headers={"Accept": "application/json"},
            )

        self.assertEqual(uploaded.status_code, 201)
        self.assertEqual(uploaded.json["results"][0]["status"], "ready")
        self.assertEqual(duplicate.status_code, 409)
        self.assertEqual(process_document.call_count, 1)
        documents = db.list_documents_for_user(user["id"])
        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0]["status"], "ready")
        self.assertEqual(documents[0]["original_name"], "notes.txt")
        self.assertEqual(documents[0]["indexed_chunks"], 2)
        stored_path = config.USER_STORAGE_DIR / str(user["id"]) / documents[0]["stored_name"]
        self.assertTrue(stored_path.is_file())
        dashboard = self.client.get("/dashboard")
        self.assertIn(b"notes.txt", dashboard.data)
        self.assertIn(b"2 indexed chunk(s)", dashboard.data)

    def test_pdf_upload_rejects_non_pdf_content_and_stores_chunk_count(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        with patch("app.process_document", return_value=3), patch(
            "app.get_user_vectorstore", return_value=object()
        ), patch("app.generate_pdf_insights", return_value=_sample_insights()):
            uploaded = self.client.post(
                "/documents/upload",
                data={
                    "csrf_token": self._token(),
                    "files": (BytesIO(_pdf_bytes()), "research.pdf"),
                },
                headers={"Accept": "application/json"},
            )
            invalid = self.client.post(
                "/documents/upload",
                data={
                    "csrf_token": self._token(),
                    "files": (BytesIO(b"not a pdf"), "fake.pdf"),
                },
                headers={"Accept": "application/json"},
            )

        self.assertEqual(uploaded.status_code, 201)
        self.assertEqual(uploaded.json["results"][0]["chunks"], 3)
        self.assertEqual(invalid.status_code, 400)
        documents = db.list_documents_for_user(user["id"])
        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0]["indexed_chunks"], 3)
        dashboard = self.client.get("/dashboard")
        self.assertIn(b"Preview", dashboard.data)
        self.assertIn(b"Reprocess", dashboard.data)
        self.assertIn(b"Document intelligence", dashboard.data)
        self.assertIn(b"What method does the document describe?", dashboard.data)

    def test_multiple_pdfs_can_be_uploaded_in_one_request(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        with patch("app.process_document", return_value=2) as process_document, patch(
            "app.get_user_vectorstore", return_value=object()
        ), patch(
            "app.generate_pdf_insights",
            side_effect=[
                _sample_insights("First", 1),
                _sample_insights("Second", 1),
            ],
        ):
            response = self.client.post(
                "/documents/upload",
                data={
                    "csrf_token": self._token(),
                    "files": [
                        (BytesIO(_pdf_bytes("First")), "first.pdf"),
                        (BytesIO(_pdf_bytes("Second")), "second.pdf"),
                    ],
                },
                headers={"Accept": "application/json"},
            )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(
            [result["status"] for result in response.json["results"]],
            ["ready", "ready"],
        )
        self.assertEqual(process_document.call_count, 2)
        self.assertEqual(
            [document["indexed_chunks"] for document in db.list_documents_for_user(user["id"])],
            [2, 2],
        )

    def test_pdf_preview_is_inline_and_only_available_to_the_owner(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        with patch("app.process_document", return_value=1), patch(
            "app.get_user_vectorstore", return_value=object()
        ), patch("app.generate_pdf_insights", return_value=_sample_insights()):
            uploaded = self.client.post(
                "/documents/upload",
                data={
                    "csrf_token": self._token(),
                    "files": (BytesIO(_pdf_bytes()), "preview.pdf"),
                },
                headers={"Accept": "application/json"},
            )
        document_id = db.list_documents_for_user(user["id"])[0]["id"]

        preview = self.client.get(
            "/documents/{}/preview".format(document_id)
        )

        self.assertEqual(uploaded.status_code, 201)
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(preview.mimetype, "application/pdf")
        self.assertTrue(preview.headers["Content-Disposition"].startswith("inline;"))
        preview.close()

        self.client.post("/logout", data={"csrf_token": self._token()})
        self._register("grace@example.com", "Grace")
        denied = self.client.get("/documents/{}/preview".format(document_id))
        self.assertEqual(denied.status_code, 404)
        denied_search = self.client.get(
            "/documents/{}/search?q=preview".format(document_id)
        )
        self.assertEqual(denied_search.status_code, 404)

    def test_pdf_search_returns_actual_page_text_and_page_numbers(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        document_id = db.create_document_record(
            user["id"], "search.pdf", "search.pdf", "pdf", 20, "search-pdf"
        )
        db.update_document_status(user["id"], document_id, "ready")
        storage_path = ensure_user_storage(user["id"]) / "search.pdf"
        storage_path.write_bytes(_pdf_bytes())
        reader = Mock()
        reader.is_encrypted = False
        reader.pages = [
            SimpleNamespace(extract_text=Mock(return_value="First page content.")),
            SimpleNamespace(
                extract_text=Mock(
                    return_value="The measured revenue increased in this section."
                )
            ),
        ]

        with patch("app.PdfReader", return_value=reader):
            searched = self.client.get(
                "/documents/{}/search?q=revenue".format(document_id)
            )
            details = self.client.get(
                "/documents/{}/search".format(document_id)
            )

        self.assertEqual(searched.status_code, 200)
        self.assertEqual(searched.json["page_count"], 2)
        self.assertEqual(searched.json["results"][0]["page_number"], 2)
        self.assertIn("revenue increased", searched.json["results"][0]["snippet"])
        self.assertEqual(details.json["results"], [])
        self.assertEqual(details.json["page_count"], 2)

    def test_pdf_citation_opens_in_authenticated_page_viewer(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        document_id = db.create_document_record(
            user["id"], "research.pdf", "research.pdf", "pdf", 20, "source-pdf"
        )
        db.update_document_status(user["id"], document_id, "ready")
        stored_path = ensure_user_storage(user["id"]) / "research.pdf"
        stored_path.write_bytes(_pdf_bytes())
        response_data = RAGResponse(
            "The paper supports this claim [S1].",
            [
                SourceCitation(
                    reference="S1",
                    document_name="research.pdf",
                    document_id=document_id,
                    page_number=2,
                    snippet="The paper supports this claim.",
                    chunk_reference="doc-{}-chunk-0001".format(document_id),
                    retrieval_score=0.9,
                )
            ],
            ReliabilityAssessment(
                score=90,
                label="High",
                retrieval_relevance=1.0,
                source_coverage=1.0,
                answer_grounding=1.0,
            ),
            retrieved_chunk_count=1,
        )

        with patch("app.get_rag") as get_rag:
            get_rag.return_value.ask.return_value = response_data
            answer = self.client.post(
                "/",
                data={
                    "csrf_token": self._token(),
                    "question": "What does the paper say?",
                },
            )
        preview = self.client.get(
            "/documents/{}/preview".format(document_id)
        )

        self.assertEqual(answer.status_code, 200)
        self.assertIn(b"Open PDF source", answer.data)
        self.assertIn(
            'data-pdf-url="/documents/{}/preview"'.format(document_id).encode(),
            answer.data,
        )
        self.assertIn(b'data-pdf-page="2"', answer.data)
        self.assertIn(b'id="pdf-viewer-panel"', answer.data)
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(preview.mimetype, "application/pdf")
        preview.close()

    def test_research_studio_renders_comparison_with_owned_page_citations(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        documents = []
        for name, content_hash in (
            ("first-study.pdf", "studio-first"),
            ("second-study.pdf", "studio-second"),
        ):
            document_id = db.create_document_record(
                user["id"], name, name, "pdf", 20, content_hash
            )
            db.update_document_status(user["id"], document_id, "ready")
            storage_path = ensure_user_storage(user["id"]) / name
            storage_path.write_bytes(_pdf_bytes(name))
            documents.append((document_id, name))

        first_source = {
            "reference": "S1",
            "document_ref": "D1",
            "document_id": documents[0][0],
            "document_name": documents[0][1],
            "page_number": 1,
            "snippet": "The first study reports a longitudinal design.",
        }
        second_source = {
            "reference": "S2",
            "document_ref": "D2",
            "document_id": documents[1][0],
            "document_name": documents[1][1],
            "page_number": 1,
            "snippet": "The second study reports a randomized design.",
        }
        report = {
            "mode": "compare",
            "summary_type": "short",
            "title": "Study methods comparison",
            "analysis_scope": "full_document",
            "overview": {
                "text": "The studies use different research designs.",
                "citations": [first_source, second_source],
            },
            "sources": [first_source, second_source],
            "comparison_table": [
                {
                    "topic": "Method",
                    "observations": [
                        {
                            "document_name": documents[0][1],
                            "text": "Longitudinal design.",
                            "citations": [first_source],
                        },
                        {
                            "document_name": documents[1][1],
                            "text": "Randomized design.",
                            "citations": [second_source],
                        },
                    ],
                }
            ],
            "sections": [
                {
                    "heading": "Differences",
                    "items": [
                        {
                            "text": "The reported methods differ.",
                            "citations": [first_source, second_source],
                        }
                    ],
                }
            ],
        }

        with patch(
            "app.generate_document_report", return_value=report
        ) as generate_report:
            response = self.client.post(
                "/research",
                data={
                    "csrf_token": self._token(),
                    "mode": "compare",
                    "summary_type": "short",
                    "document_ids": [
                        str(documents[0][0]),
                        str(documents[1][0]),
                    ],
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Research Studio", response.data)
        self.assertIn(b"Comparison table", response.data)
        self.assertIn(b"Longitudinal design.", response.data)
        self.assertIn(b"Randomized design.", response.data)
        self.assertIn(
            '/documents/{}/preview#page=1'.format(documents[0][0]).encode(),
            response.data,
        )
        self.assertIn(
            '/documents/{}/preview#page=1'.format(documents[1][0]).encode(),
            response.data,
        )
        selected = generate_report.call_args.args[0]
        self.assertEqual(
            [document["id"] for document in selected],
            [documents[0][0], documents[1][0]],
        )
        self.assertEqual(generate_report.call_args.args[1:], ("compare", "short"))
        with db.get_connection() as connection:
            saved_report = connection.execute(
                "SELECT id FROM research_reports WHERE user_id = ?",
                (user["id"],),
            ).fetchone()
        export = self.client.get(
            "/research/reports/{}/export.md".format(saved_report["id"])
        )
        self.assertEqual(export.status_code, 200)
        self.assertIn("text/markdown", export.content_type)
        self.assertIn("Study methods comparison", export.get_data(as_text=True))
        self.assertIn("[S1]", export.get_data(as_text=True))

        self.client.post("/logout", data={"csrf_token": self._token()})
        self._register("grace@example.com", "Grace")
        unauthorized_export = self.client.get(
            "/research/reports/{}/export.md".format(saved_report["id"])
        )
        self.assertEqual(unauthorized_export.status_code, 404)

    def test_research_studio_rejects_another_users_document(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        document_id = db.create_document_record(
            user["id"],
            "private-study.pdf",
            "private-study.pdf",
            "pdf",
            20,
            "studio-private",
        )
        db.update_document_status(user["id"], document_id, "ready")
        self.client.post("/logout", data={"csrf_token": self._token()})
        self._register("grace@example.com", "Grace")

        with patch("app.generate_document_report") as generate_report:
            response = self.client.post(
                "/research",
                data={
                    "csrf_token": self._token(),
                    "mode": "summary",
                    "summary_type": "short",
                    "document_ids": [str(document_id)],
                },
            )

        self.assertEqual(response.status_code, 404)
        generate_report.assert_not_called()

    def test_study_mode_generates_owned_quiz_and_persists_attempt_scores(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        document_id = db.create_document_record(
            user["id"], "study.pdf", "study.pdf", "pdf", 20, "study-material"
        )
        db.update_document_status(user["id"], document_id, "ready")
        source = {
            "reference": "S1",
            "document_ref": "D1",
            "document_id": document_id,
            "document_name": "study.pdf",
            "page_number": 1,
            "snippet": "The measured study reported a 12 percent increase.",
        }
        material = {
            "title": "Measured study quiz",
            "mode": "quiz",
            "mode_label": "Multiple-choice quiz",
            "difficulty": "medium",
            "analysis_scope": "full_document",
            "items": [
                {
                    "front": "What increase did the study report?",
                    "options": ["5 percent", "12 percent", "20 percent", "25 percent"],
                    "correct_index": 1,
                    "back": "12 percent",
                    "explanation": "The cited excerpt states 12 percent.",
                    "citations": [source],
                }
            ],
            "sources": [source],
        }
        storage_path = ensure_user_storage(user["id"]) / "study.pdf"
        storage_path.write_bytes(_pdf_bytes("Measured study"))
        with patch("app.generate_study_material", return_value=material) as generate:
            response = self.client.post(
                "/study",
                data={
                    "csrf_token": self._token(),
                    "mode": "quiz",
                    "difficulty": "medium",
                    "item_count": "1",
                    "document_ids": [str(document_id)],
                },
                follow_redirects=True,
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"What increase did the study report?", response.data)
        self.assertIn(b'name="answer_0"', response.data)
        self.assertNotIn(b"The cited excerpt states 12 percent.", response.data)
        self.assertEqual(
            [document["id"] for document in generate.call_args.args[0]],
            [document_id],
        )
        with db.get_connection() as connection:
            study_set = connection.execute(
                "SELECT * FROM study_sets WHERE user_id = ?", (user["id"],)
            ).fetchone()
        self.assertIsNotNone(study_set)

        completed = self.client.post(
            "/study/{}/attempts".format(study_set["id"]),
            data={"csrf_token": self._token(), "answer_0": "1"},
            follow_redirects=True,
        )
        self.assertEqual(completed.status_code, 200)
        self.assertIn(b"1 / 1", completed.data)
        self.assertIn(b"The cited excerpt states 12 percent.", completed.data)
        attempts = db.list_study_attempts_for_user(user["id"], study_set["id"])
        self.assertEqual(len(attempts), 1)
        self.assertEqual(attempts[0]["correct_answers"], 1)
        self.assertEqual(attempts[0]["score_percent"], 100.0)

        incorrect = self.client.post(
            "/study/{}/attempts".format(study_set["id"]),
            data={"csrf_token": self._token(), "answer_0": "0"},
            follow_redirects=True,
        )
        self.assertEqual(incorrect.status_code, 200)
        self.assertIn(b"0 / 1", incorrect.data)
        self.assertIn(b"Latest quiz score: 0.0%", incorrect.data)

        self.client.post("/logout", data={"csrf_token": self._token()})
        self._register("grace@example.com", "Grace")
        self.assertEqual(
            self.client.get(
                "/study?set_id={}".format(study_set["id"])
            ).status_code,
            404,
        )
        with patch("app.generate_study_material") as generate:
            forbidden_document = self.client.post(
                "/study",
                data={
                    "csrf_token": self._token(),
                    "mode": "quiz",
                    "difficulty": "easy",
                    "item_count": "1",
                    "document_ids": [str(document_id)],
                },
            )
        self.assertEqual(forbidden_document.status_code, 404)
        generate.assert_not_called()

    def test_analysis_failure_does_not_fail_indexing_and_can_be_retried(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        with patch("app.process_document", return_value=2), patch(
            "app.get_user_vectorstore", return_value=object()
        ), patch(
            "app.generate_pdf_insights",
            side_effect=[
                RuntimeError("Groq is unavailable"),
                _sample_insights("Research method"),
            ],
        ):
            uploaded = self.client.post(
                "/documents/upload",
                data={
                    "csrf_token": self._token(),
                    "files": (BytesIO(_pdf_bytes()), "paper.pdf"),
                },
                headers={"Accept": "application/json"},
            )
            document = db.list_documents_for_user(user["id"])[0]
            dashboard = self.client.get("/dashboard")
            retried = self.client.post(
                "/documents/{}/analyze".format(document["id"]),
                data={"csrf_token": self._token()},
                headers={"Accept": "application/json"},
            )

        self.assertEqual(uploaded.status_code, 201)
        self.assertEqual(uploaded.json["results"][0]["status"], "ready")
        self.assertEqual(uploaded.json["results"][0]["analysis_status"], "failed")
        self.assertEqual(document["status"], "ready")
        self.assertEqual(document["indexed_chunks"], 2)
        self.assertIn(b"Try AI analysis again", dashboard.data)
        self.assertEqual(retried.status_code, 200)
        updated = db.get_document_for_user(user["id"], document["id"])
        self.assertEqual(updated["analysis_status"], "ready")
        self.assertEqual(updated["page_count"], 1)

    def test_generated_question_prefills_chat_composer(self):
        self._register()

        response = self.client.get(
            "/?question=What+method+does+the+document+describe%3F"
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(
            b">What method does the document describe?</textarea>",
            response.data,
        )

    def test_ready_document_can_be_reprocessed_and_chunk_count_is_updated(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        vectorstore = SimpleNamespace(delete=Mock())
        with patch("app.process_document", side_effect=[2, 5]) as process_document, patch(
            "app.get_user_vectorstore", return_value=vectorstore
        ):
            uploaded = self.client.post(
                "/documents/upload",
                data={
                    "csrf_token": self._token(),
                    "files": (BytesIO(b"existing notes"), "notes.txt"),
                },
                headers={"Accept": "application/json"},
            )
            document_id = db.list_documents_for_user(user["id"])[0]["id"]
            reprocessed = self.client.post(
                "/documents/{}/reprocess".format(document_id),
                data={"csrf_token": self._token()},
                headers={"Accept": "application/json"},
            )

        self.assertEqual(uploaded.status_code, 201)
        self.assertEqual(reprocessed.status_code, 201)
        self.assertEqual(reprocessed.json["results"][0]["chunks"], 5)
        self.assertEqual(process_document.call_count, 2)
        vectorstore.delete.assert_called_once_with(filter={"document_id": document_id})
        document = db.get_document_for_user(user["id"], document_id)
        self.assertEqual(document["status"], "ready")
        self.assertEqual(document["indexed_chunks"], 5)

    def test_upload_rejects_unsupported_and_oversized_files(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        unsupported = self.client.post(
            "/documents/upload",
            data={
                "csrf_token": self._token(),
                "files": (BytesIO(b"not allowed"), "program.exe"),
            },
            headers={"Accept": "application/json"},
        )
        self.assertEqual(unsupported.status_code, 400)

        with patch.object(config, "MAX_UPLOAD_SIZE_BYTES", 3):
            oversized = self.client.post(
                "/documents/upload",
                data={
                    "csrf_token": self._token(),
                    "files": (BytesIO(b"four"), "large.txt"),
                },
                headers={"Accept": "application/json"},
            )
        self.assertEqual(oversized.status_code, 413)
        self.assertEqual(db.dashboard_counts(user["id"])["documents"], 0)

    def test_user_cannot_delete_another_users_document(self):
        self._register("ada@example.com", "Ada")
        ada = db.get_user_by_email("ada@example.com")
        with patch("app.process_document", return_value=1), patch(
            "app.get_user_vectorstore", return_value=object()
        ):
            response = self.client.post(
                "/documents/upload",
                data={
                    "csrf_token": self._token(),
                    "files": (BytesIO(b"private"), "notes.txt"),
                },
                headers={"Accept": "application/json"},
            )
        document_id = db.list_documents_for_user(ada["id"])[0]["id"]

        self.client.post("/logout", data={"csrf_token": self._token()})
        self._register("grace@example.com", "Grace")
        denied = self.client.post(
            "/documents/{}/delete".format(document_id),
            data={"csrf_token": self._token()},
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(denied.status_code, 404)
        self.assertIsNotNone(db.get_document_for_user(ada["id"], document_id))

    def test_user_can_delete_owned_document_and_its_vectors(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        with patch("app.process_document", return_value=1), patch(
            "app.get_user_vectorstore", return_value=object()
        ):
            self.client.post(
                "/documents/upload",
                data={
                    "csrf_token": self._token(),
                    "files": (BytesIO(b"private"), "notes.txt"),
                },
                headers={"Accept": "application/json"},
            )
        document = db.list_documents_for_user(user["id"])[0]
        with patch("app.get_user_vectorstore") as get_vectorstore:
            deleted = self.client.post(
                "/documents/{}/delete".format(document["id"]),
                data={"csrf_token": self._token()},
            )

        self.assertEqual(deleted.status_code, 302)
        self.assertIsNone(db.get_document_for_user(user["id"], document["id"]))
        self.assertFalse(
            (config.USER_STORAGE_DIR / str(user["id"]) / document["stored_name"]).exists()
        )
        get_vectorstore.return_value.delete.assert_called_once_with(
            filter={"document_id": document["id"]}
        )

    def test_user_vectorstore_uses_a_private_namespace(self):
        class FakeEmbedding:
            def __init__(self, _model_name):
                pass

            def get_model(self):
                return "embedding"

        class FakePineconeStore:
            def __init__(self, _index_name, _embedding):
                pass

            def connect(self, namespace=None):
                return SimpleNamespace(namespace=namespace)

        embedding_module = ModuleType("embeddings.sentence_transformer")
        embedding_module.SentenceEmbedding = FakeEmbedding
        vectorstore_module = ModuleType("vectorstores.pinecone_store")
        vectorstore_module.PineconeStore = FakePineconeStore
        original_embedding = app_module._embedding
        original_vectorstores = app_module._user_vectorstores
        app_module._embedding = None
        app_module._user_vectorstores = {}
        try:
            with patch.dict(
                sys.modules,
                {
                    "embeddings.sentence_transformer": embedding_module,
                    "vectorstores.pinecone_store": vectorstore_module,
                },
            ):
                first = app_module.get_user_vectorstore(23)
                second = app_module.get_user_vectorstore(24)
        finally:
            app_module._embedding = original_embedding
            app_module._user_vectorstores = original_vectorstores

        self.assertEqual(first.namespace, "user-23")
        self.assertEqual(second.namespace, "user-24")

    def test_failed_upload_can_be_retried_and_replaced(self):
        self._register()
        user = db.get_user_by_email("ada@example.com")
        with patch("app.process_document", side_effect=RuntimeError("index down")), patch(
            "app.get_user_vectorstore", return_value=SimpleNamespace(delete=lambda **_kwargs: None)
        ):
            failed = self.client.post(
                "/documents/upload",
                data={
                    "csrf_token": self._token(),
                    "files": (BytesIO(b"private notes"), "notes.txt"),
                },
                headers={"Accept": "application/json"},
            )
        self.assertEqual(failed.status_code, 422)
        document = db.list_documents_for_user(user["id"])[0]
        self.assertEqual(document["status"], "failed")

        with patch("app.process_document", return_value=4) as process_document, patch(
            "app.get_user_vectorstore", return_value=SimpleNamespace(delete=lambda **_kwargs: None)
        ):
            retried = self.client.post(
                "/documents/{}/retry".format(document["id"]),
                data={"csrf_token": self._token()},
                headers={"Accept": "application/json"},
            )
        self.assertEqual(retried.status_code, 201)
        self.assertEqual(process_document.call_count, 1)
        self.assertEqual(db.get_document_for_user(user["id"], document["id"])["status"], "ready")

        vectorstore = SimpleNamespace(delete=lambda **_kwargs: None)
        with patch("app.process_document", return_value=2), patch(
            "app.get_user_vectorstore", return_value=vectorstore
        ):
            replaced = self.client.post(
                "/documents/{}/replace".format(document["id"]),
                data={
                    "csrf_token": self._token(),
                    "files": (BytesIO(b"revised notes"), "revised.txt"),
                },
                headers={"Accept": "application/json"},
            )
        self.assertEqual(replaced.status_code, 201)
        updated = db.get_document_for_user(user["id"], document["id"])
        self.assertEqual(updated["original_name"], "revised.txt")
        self.assertEqual(updated["status"], "ready")
        self.assertEqual(db.dashboard_counts(user["id"])["documents"], 1)

        self.client.post("/logout", data={"csrf_token": self._token()})
        self._register("grace@example.com", "Grace")
        denied = self.client.post(
            "/documents/{}/replace".format(document["id"]),
            data={
                "csrf_token": self._token(),
                "files": (BytesIO(b"stolen"), "stolen.txt"),
            },
            headers={"Accept": "application/json"},
        )
        self.assertEqual(denied.status_code, 404)
        self.assertEqual(
            db.get_document_for_user(user["id"], document["id"])["original_name"],
            "revised.txt",
        )


if __name__ == "__main__":
    unittest.main()
