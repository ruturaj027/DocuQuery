import csv
import io
import json
import math
import re
from dataclasses import asdict
from datetime import date, timedelta

from flask import Flask, Response, abort, current_app, flash, g, jsonify, redirect, render_template, render_template_string, request, send_file, session, url_for
from pypdf import PdfReader

import config
from auth import (
    admin_required,
    authenticate,
    bootstrap_admin,
    csrf_token,
    ensure_user_storage,
    load_request_user,
    login_required,
    login_user,
    logout_user,
    register_user,
    request_password_reset,
    reset_password,
    safe_next_url,
    validate_csrf,
)
from db import (
    FEEDBACK_REASON_LABELS,
    add_feedback,
    add_message,
    add_processing_record,
    add_research_report,
    add_study_attempt,
    add_study_set,
    admin_counts,
    admin_feedback_analytics,
    admin_feedback_records,
    clear_conversation,
    create_document_record,
    create_conversation,
    dashboard_counts,
    delete_conversation,
    delete_document_record,
    get_document_by_hash,
    get_conversation_for_user,
    get_document_for_user,
    get_feedback_for_user_message,
    get_feedback_context_for_user,
    get_research_report_for_user,
    get_study_attempt_for_user,
    get_study_set_for_user,
    init_db,
    list_conversations_for_user,
    list_documents_for_user,
    list_ready_documents_for_user,
    list_messages_for_user,
    set_feedback_resolved,
    list_study_attempts_for_user,
    list_study_sets_for_user,
    rename_conversation,
    replace_user_message_and_add_answer,
    replace_document_file,
    update_conversation_document_selection,
    update_document_analysis,
    update_document_status,
)
from documents import UploadValidationError, process_document, save_uploaded_file
from document_analysis import generate_pdf_insights
from document_studio import (
    MAX_STUDIO_DOCUMENTS,
    MAX_STUDY_ITEMS,
    SUMMARY_TYPES,
    STUDY_DIFFICULTIES,
    STUDY_MODE_LABELS,
    DocumentStudioError,
    generate_document_report,
    generate_study_material,
    research_report_markdown,
)


_embedding = None
_user_vectorstores = {}
_rag_by_user = {}
_user_keyword_indexes = {}


def _spreadsheet_safe(value):
    text = "" if value is None else str(value)
    if text.lstrip(" \t\r\n").startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


def get_user_vectorstore(user_id):
    """Return a Pinecone namespace that is private to one authenticated user."""
    global _embedding
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id < 1:
        raise ValueError("Invalid user id")
    if _embedding is None:
        from embeddings.sentence_transformer import SentenceEmbedding

        embedding = SentenceEmbedding(config.EMBEDDING_MODEL).get_model()
        _embedding = embedding
    if user_id not in _user_vectorstores:
        from vectorstores.pinecone_store import PineconeStore

        _user_vectorstores[user_id] = PineconeStore(
            config.PINECONE_INDEX_NAME, _embedding
        ).connect(namespace="user-{}".format(user_id))
    return _user_vectorstores[user_id]


def owned_document_path(user_id, document):
    folder = ensure_user_storage(user_id).resolve()
    stored_path = (folder / document["stored_name"]).resolve()
    if not stored_path.is_relative_to(folder):
        abort(404)
    return stored_path


def get_user_keyword_index(user_id):
    """Build/cache BM25 chunks from ready documents owned by this user."""
    from documents import prepare_document_chunks
    from retrievers.hybrid import BM25Index

    documents = [
        document
        for document in list_documents_for_user(user_id)
        if document["status"] == "ready"
    ]
    cache_key = tuple(
        (
            document["id"],
            document["content_hash"],
            document["stored_name"],
            document["uploaded_at"],
            document["processed_at"],
        )
        for document in documents
    )
    cached = _user_keyword_indexes.get(user_id)
    if cached is not None and cached[0] == cache_key:
        return cached[1]

    chunks = []
    for document in documents:
        stored_path = owned_document_path(user_id, document)
        if not stored_path.is_file():
            raise FileNotFoundError(
                "The indexed document file is missing: {}".format(
                    document["original_name"]
                )
            )
        chunks.extend(
            prepare_document_chunks(
                stored_path,
                document["file_type"],
                document["original_name"],
                user_id,
                document["id"],
            )
        )

    index = BM25Index(chunks)
    _user_keyword_indexes[user_id] = (cache_key, index)
    return index


def index_owned_document(user_id, document):
    """Chunk and index a file that already belongs to this user."""
    update_document_status(user_id, document["id"], "processing")
    stored_path = ensure_user_storage(user_id) / document["stored_name"]
    try:
        chunk_count = process_document(
            stored_path,
            document["file_type"],
            document["original_name"],
            user_id,
            document["id"],
            get_user_vectorstore(user_id),
        )
        update_document_status(
            user_id, document["id"], "ready", indexed_chunks=chunk_count
        )
        add_processing_record(
            user_id,
            document["id"],
            "index",
            "ready",
            "{} chunk(s) indexed".format(chunk_count),
        )
    except Exception:
        current_app.logger.exception(
            "Document processing failed for user %s, document %s",
            user_id,
            document["id"],
        )
        try:
            get_user_vectorstore(user_id).delete(
                filter={"document_id": document["id"]}
            )
        except Exception:
            current_app.logger.exception(
                "Failed to clean up partial vectors for document %s",
                document["id"],
            )
        update_document_status(
            user_id,
            document["id"],
            "failed",
            "Processing failed; see server log.",
        )
        add_processing_record(
            user_id,
            document["id"],
            "index",
            "failed",
            "Processing failed; see server log.",
        )
        return {
            "name": document["original_name"],
            "status": "failed",
            "error": "Processing failed. Check the file format and server log.",
            "http_status": 422,
        }

    result = {
        "name": document["original_name"],
        "status": "ready",
        "chunks": chunk_count,
        "http_status": 201,
    }
    if document["file_type"] == "pdf":
        result.update(analyze_owned_pdf(user_id, document))
    return result


def analyze_owned_pdf(user_id, document):
    """Generate and persist PDF insights without changing indexing status."""
    if not update_document_analysis(user_id, document["id"], "processing"):
        raise RuntimeError("The PDF could not be marked for analysis.")
    stored_path = owned_document_path(user_id, document)
    try:
        insights = generate_pdf_insights(stored_path, document["original_name"])
    except Exception:
        current_app.logger.exception(
            "PDF insight generation failed for user %s, document %s",
            user_id,
            document["id"],
        )
        message = (
            "The document is indexed, but AI insights could not be generated. "
            "Check the configured Groq connection and try again."
        )
        if not update_document_analysis(
            user_id, document["id"], "failed", error_message=message
        ):
            current_app.logger.warning(
                "Could not mark document %s analysis as failed for user %s.",
                document["id"],
                user_id,
            )
        if add_processing_record(
            user_id, document["id"], "analysis", "failed", message
        ) is None:
            current_app.logger.warning(
                "Could not save failed analysis event for document %s, user %s.",
                document["id"],
                user_id,
            )
        return {
            "analysis_status": "failed",
            "analysis_error": message,
        }

    if not update_document_analysis(
        user_id,
        document["id"],
        "ready",
        page_count=insights["page_count"],
        insights_json=json.dumps(insights, ensure_ascii=False),
    ):
        raise RuntimeError("The PDF insights could not be saved.")
    if add_processing_record(
        user_id,
        document["id"],
        "analysis",
        "ready",
        "AI insights generated from {} page(s)".format(insights["page_count"]),
    ) is None:
        raise RuntimeError("The successful PDF analysis event could not be saved.")
    return {"analysis_status": "ready", "insights": insights}


def current_groq_settings():
    defaults = {
        "model_name": config.GROQ_MODEL,
        "temperature": 0.0,
        "max_output_tokens": config.GROQ_DEFAULT_MAX_OUTPUT_TOKENS,
        "streaming": False,
    }
    saved = session.get("groq_settings")
    if not isinstance(saved, dict):
        return defaults
    model_name = saved.get("model_name")
    temperature = saved.get("temperature")
    max_output_tokens = saved.get("max_output_tokens")
    streaming = saved.get("streaming")
    if model_name not in config.GROQ_MODELS:
        model_name = defaults["model_name"]
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or not 0 <= temperature <= 2
    ):
        temperature = defaults["temperature"]
    if (
        isinstance(max_output_tokens, bool)
        or not isinstance(max_output_tokens, int)
        or max_output_tokens not in config.GROQ_OUTPUT_TOKEN_OPTIONS
    ):
        max_output_tokens = defaults["max_output_tokens"]
    if not isinstance(streaming, bool):
        streaming = defaults["streaming"]
    return {
        "model_name": model_name,
        "temperature": float(temperature),
        "max_output_tokens": max_output_tokens,
        "streaming": streaming,
    }


def parse_groq_settings(form):
    current = current_groq_settings()
    model_name = form.get("model_name", current["model_name"]).strip()
    if model_name not in config.GROQ_MODELS:
        abort(400, "Choose a model configured by the administrator.")
    try:
        temperature = float(
            form.get("temperature", str(current["temperature"]))
        )
        max_output_tokens = int(
            form.get(
                "max_output_tokens", str(current["max_output_tokens"])
            )
        )
    except ValueError:
        abort(400, "Invalid model generation settings.")
    if (
        not math.isfinite(temperature)
        or not 0 <= temperature <= 2
        or round(temperature, 1) != temperature
    ):
        abort(400, "Temperature must be between 0 and 2 in 0.1 increments.")
    if max_output_tokens not in config.GROQ_OUTPUT_TOKEN_OPTIONS:
        abort(400, "Choose an output-token limit configured by the administrator.")
    return {
        "model_name": model_name,
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
        "streaming": form.get("streaming") == "1",
    }


def get_rag(
    user_id,
    model_name=None,
    temperature=0.0,
    max_output_tokens=None,
    streaming=False,
):
    """Build a user-scoped RAG pipeline with the requested configured Groq settings."""
    model_name = model_name or config.GROQ_MODEL
    if max_output_tokens is None:
        max_output_tokens = config.GROQ_DEFAULT_MAX_OUTPUT_TOKENS
    if model_name not in config.GROQ_MODELS:
        raise ValueError("The selected Groq model is not configured.")
    cache_key = (
        user_id,
        model_name,
        float(temperature),
        max_output_tokens,
        streaming,
    )
    if cache_key not in _rag_by_user:
        from llms.groq_llama import GroqLLM
        from pipeline import RAGPipeline
        from retrievers.retriever import Retriever

        user_vectorstore = get_user_vectorstore(user_id)

        def keyword_search(query, document_ids, k):
            return get_user_keyword_index(user_id).search(
                query, document_ids=document_ids, k=k
            )

        for existing_key in list(_rag_by_user):
            if (
                isinstance(existing_key, tuple)
                and existing_key[0] == user_id
            ):
                del _rag_by_user[existing_key]
        _rag_by_user[cache_key] = RAGPipeline(
            Retriever(user_vectorstore, keyword_search=keyword_search),
            GroqLLM(
                model_name=model_name,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                streaming=streaming,
            ),
        )
    return _rag_by_user[cache_key]

PAGE = """
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta name="theme-color" content="#f7f8fc">
    <title>DocuQuery — Document assistant</title>
    <style>
      :root {
        color-scheme: light;
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        color: #172033;
        background: #f7f8fc;
      }
      * { box-sizing: border-box; }
      body {
        min-height: 100vh;
        margin: 0;
        background:
          radial-gradient(ellipse at 12% 0%, rgba(119, 104, 255, .10), transparent 34rem),
          radial-gradient(ellipse at 100% 30%, rgba(66, 199, 186, .09), transparent 30rem),
          #f7f8fc;
      }
      .shell { width: min(100% - 40px, 920px); margin: 0 auto; }
      header {
        height: 82px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        border-bottom: 1px solid rgba(32, 45, 70, .08);
      }
      .brand { display: flex; align-items: center; gap: 11px; }
      .brand-mark {
        width: 39px;
        height: 39px;
        display: grid;
        place-items: center;
        border-radius: 13px;
        color: white;
        background: linear-gradient(145deg, #7668f5, #4a9cf5);
        box-shadow: 0 7px 18px rgba(100, 105, 235, .25);
      }
      .brand-name { font-size: 16px; font-weight: 750; letter-spacing: -.4px; }
      .brand-caption {
        display: block;
        margin-top: 1px;
        color: #8891a5;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.25px;
      }
      .status {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 8px 12px;
        border: 1px solid #e6e9f1;
        border-radius: 999px;
        background: rgba(255, 255, 255, .75);
        color: #627087;
        font-size: 12px;
        font-weight: 600;
      }
      .status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #39bd8a;
        box-shadow: 0 0 0 3px rgba(57, 189, 138, .13);
      }
      .account { display: flex; align-items: center; gap: 10px; }
      .account-link, .account-logout {
        border: 1px solid #e6e9f1;
        border-radius: 999px;
        background: rgba(255, 255, 255, .75);
        color: #627087;
        font: inherit;
        font-size: 12px;
        font-weight: 650;
        text-decoration: none;
        cursor: pointer;
      }
      .account-link { padding: 8px 12px; }
      .account-logout { padding: 8px 12px; }
      .account-name { color: #627087; font-size: 12px; font-weight: 650; }
      main { padding: 76px 0 68px; }
      .intro { max-width: 660px; margin: 0 auto 34px; text-align: center; }
      .eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        color: #7164dd;
        font-size: 11px;
        font-weight: 750;
        letter-spacing: 1.5px;
        text-transform: uppercase;
      }
      h1 {
        margin: 15px 0 12px;
        font-size: clamp(36px, 6vw, 56px);
        line-height: 1.05;
        letter-spacing: -2.7px;
      }
      h1 span {
        color: #7065e8;
        background: linear-gradient(100deg, #7065e8, #419ddc);
        background-clip: text;
        -webkit-text-fill-color: transparent;
      }
      .intro p { margin: 0; color: #778198; font-size: 15px; line-height: 1.7; }
      .composer {
        max-width: 760px;
        margin: 0 auto;
        padding: 10px;
        border: 1px solid rgba(221, 225, 237, .9);
        border-radius: 20px;
        background: rgba(255, 255, 255, .92);
        box-shadow: 0 18px 55px rgba(42, 52, 82, .09), 0 2px 6px rgba(42, 52, 82, .04);
        transition: border-color .2s, box-shadow .2s;
      }
      .composer:focus-within {
        border-color: #b7b0fa;
        box-shadow: 0 18px 55px rgba(42, 52, 82, .10), 0 0 0 4px rgba(112, 101, 232, .08);
      }
      .composer label {
        display: block;
        padding: 10px 12px 0;
        color: #647087;
        font-size: 12px;
        font-weight: 700;
      }
      textarea {
        width: 100%;
        min-height: 92px;
        resize: vertical;
        padding: 12px;
        border: 0;
        outline: 0;
        background: transparent;
        color: #202a3d;
        font: inherit;
        font-size: 16px;
        line-height: 1.6;
      }
      textarea::placeholder { color: #a4acbd; }
      .model-notice { margin: 0 12px 8px; color: #9a5c14; font-size: 11px; }
      .generation-metrics { margin-top: 12px; color: #7d879a; font-size: 11px; }
      .generation-metrics summary { width: fit-content; cursor: pointer; font-weight: 700; }
      .generation-metrics p { margin: 6px 0 0; line-height: 1.5; }
      .history-search { display: flex; gap: 5px; }
      .history-search input {
        width: 100%; min-width: 0; padding: 8px 9px;
        border: 1px solid #e1e5f0; border-radius: 8px; background: #fff;
        color: #46536b; font: inherit; font-size: 12px;
      }
      .history-search button, .history-search-clear {
        padding: 7px; border: 1px solid #e1e5f0; border-radius: 8px;
        background: #fff; color: #58667d; font: inherit; font-size: 11px;
        text-decoration: none; cursor: pointer;
      }
      .history-search-clear { align-self: start; width: fit-content; }
      .composer-footer {
        position: relative;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        padding: 9px 10px 8px 12px;
        border-top: 1px solid #f0f1f6;
      }
      .composer-actions { display: flex; align-items: center; gap: 8px; }
      .composer-note { color: #9aa2b2; font-size: 11px; }
      .attachment-control { display: flex; min-width: 0; align-items: center; gap: 9px; }
      .attachment-toggle {
        display: grid;
        width: 34px;
        height: 34px;
        flex: 0 0 auto;
        place-items: center;
        border: 1px solid #e2e5ee;
        border-radius: 50%;
        background: white;
        color: #59667d;
        cursor: pointer;
        transition: border-color .18s, background .18s, color .18s;
      }
      .attachment-toggle:hover, .attachment-toggle[aria-expanded="true"] {
        border-color: #c9c4f2;
        background: #f5f4ff;
        color: #655bd2;
      }
      .attachment-toggle svg { width: 18px; height: 18px; }
      .attachment-summary {
        overflow: hidden;
        color: #9aa2b2;
        font-size: 11px;
        text-overflow: ellipsis;
        white-space: nowrap;
      }
      .attachment-picker {
        position: absolute;
        z-index: 30;
        bottom: calc(100% + 10px);
        left: 0;
        display: grid;
        width: min(340px, calc(100vw - 48px));
        max-height: min(360px, 60vh);
        gap: 8px;
        overflow-y: auto;
        padding: 14px;
        border: 1px solid #e3e6ef;
        border-radius: 14px;
        background: white;
        box-shadow: 0 14px 36px rgba(32, 42, 65, .16);
      }
      .attachment-picker[hidden] { display: none; }
      .attachment-picker-title { margin: 0; color: #303a50; font-size: 13px; font-weight: 750; }
      .attachment-picker-note { margin: 0; color: #7c879b; font-size: 11px; line-height: 1.5; }
      .attachment-options { display: grid; gap: 3px; }
      .attachment-option {
        display: flex;
        align-items: flex-start;
        gap: 9px;
        padding: 8px 6px;
        border-radius: 8px;
        cursor: pointer;
      }
      .attachment-option:hover { background: #f6f6fc; }
      .attachment-option input { margin: 2px 0 0; accent-color: #7065e8; }
      .attachment-option span { min-width: 0; overflow-wrap: anywhere; color: #46536b; font-size: 12px; }
      .attachment-upload-link { color: #655bd2; font-size: 11px; font-weight: 700; text-decoration: none; }
      .attachment-upload-link:hover { text-decoration: underline; }
      .ask-button {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        gap: 9px;
        min-height: 43px;
        padding: 0 17px;
        border: 0;
        border-radius: 12px;
        background: linear-gradient(110deg, #7568ee, #5585ef);
        color: white;
        font: inherit;
        font-size: 13px;
        font-weight: 700;
        cursor: pointer;
        box-shadow: 0 5px 12px rgba(98, 105, 229, .22);
        transition: transform .18s, box-shadow .18s, opacity .18s;
      }
      .ask-button:hover { transform: translateY(-1px); box-shadow: 0 8px 17px rgba(98, 105, 229, .28); }
      .ask-button:focus-visible, .suggestion:focus-visible { outline: 3px solid #b9b3ff; outline-offset: 3px; }
      .ask-button:disabled { cursor: wait; opacity: .7; }
      .suggestions { max-width: 760px; margin: 24px auto 0; }
      .suggestions-label {
        margin: 0 0 11px 2px;
        color: #8992a6;
        font-size: 11px;
        font-weight: 750;
        letter-spacing: 1.1px;
        text-transform: uppercase;
      }
      .suggestion-list { display: flex; flex-wrap: wrap; gap: 9px; }
      .suggestion {
        padding: 9px 13px;
        border: 1px solid #e6e8f0;
        border-radius: 999px;
        background: rgba(255, 255, 255, .7);
        color: #69758b;
        font: inherit;
        font-size: 12px;
        cursor: pointer;
        transition: border-color .18s, color .18s, background .18s;
      }
      .suggestion:hover { border-color: #c8c2fa; background: white; color: #655bd2; }
      .answer-card {
        max-width: 760px;
        margin: 30px auto 0;
        overflow: hidden;
        border: 1px solid #e4e7f0;
        border-radius: 18px;
        background: white;
        box-shadow: 0 12px 35px rgba(42, 52, 82, .07);
        animation: rise-in .35s ease-out both;
      }
      .answer-heading {
        display: flex;
        align-items: center;
        gap: 11px;
        padding: 18px 22px;
        border-bottom: 1px solid #f0f1f6;
      }
      .answer-icon {
        width: 32px;
        height: 32px;
        display: grid;
        place-items: center;
        border-radius: 10px;
        background: #f0efff;
        color: #6d63df;
      }
      .answer-title { font-size: 13px; font-weight: 750; }
      .answer-subtitle { margin-top: 2px; color: #98a0b0; font-size: 11px; }
      .answer-body { padding: 21px 23px 24px; }
      .asked-question {
        margin: 0 0 13px;
        color: #8992a6;
        font-size: 12px;
        font-weight: 650;
      }
      .answer-text { margin: 0; color: #364157; font-size: 15px; line-height: 1.8; white-space: pre-wrap; }
      .sources { margin-top: 20px; padding-top: 16px; border-top: 1px solid #f0f1f6; }
      .sources-title { margin: 0 0 10px; color: #4d5b73; font-size: 12px; font-weight: 750; }
      .source-card { margin-top: 8px; border: 1px solid #e8ebf3; border-radius: 12px; background: #fbfcff; }
      .source-card summary { padding: 11px 13px; color: #4d5b73; font-size: 12px; font-weight: 700; cursor: pointer; }
      .source-snippet { margin: 0; padding: 0 13px 10px; color: #68758b; font-size: 12px; line-height: 1.6; white-space: pre-wrap; }
      .source-score { display: block; padding: 0 13px 11px; color: #8992a6; font-size: 11px; }
      .source-open { margin: 0 13px 12px; padding: 7px 10px; border: 1px solid #dedbf9; border-radius: 8px; background: #f5f4ff; color: #5f55c7; font: inherit; font-size: 11px; font-weight: 700; cursor: pointer; }
      .retrieval-debug { margin-top: 16px; border: 1px solid #e8ebf3; border-radius: 12px; background: #fbfcff; }
      .retrieval-debug summary { padding: 11px 13px; color: #59667d; font-size: 12px; font-weight: 700; cursor: pointer; }
      .retrieval-debug-body { padding: 0 13px 13px; color: #68758b; font-size: 12px; line-height: 1.6; }
      .retrieval-debug-body p { margin: 7px 0; overflow-wrap: anywhere; }
      .retrieval-debug-results { margin: 8px 0; padding-left: 22px; }
      .retrieval-debug-results li { margin: 10px 0; }
      .retrieval-debug-results blockquote { margin: 5px 0; padding-left: 9px; border-left: 2px solid #dcd9fb; white-space: pre-wrap; overflow-wrap: anywhere; }
      .retrieval-debug-body pre { max-height: 300px; margin: 6px 0 0; padding: 10px; overflow: auto; border-radius: 8px; background: #f2f4fa; color: #46536b; font: 11px/1.5 ui-monospace, SFMono-Regular, Consolas, monospace; white-space: pre-wrap; overflow-wrap: anywhere; }
      .feedback-form { margin-top: 22px; padding-top: 18px; border-top: 1px solid #e8ebf3; }
      .feedback-form label { display: block; margin-bottom: 8px; font-weight: 700; }
      .feedback-form textarea { min-height: 76px; }
      .feedback-form select { width: 100%; min-height: 42px; margin: 0 0 12px; padding: 9px 11px; border: 1px solid #dfe4ef; border-radius: 11px; background: #fff; color: #34415d; font: inherit; }
      .feedback-actions { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
      .feedback-button { padding: 9px 13px; border: 1px solid #dfe4ef; border-radius: 11px; background: #f4f6fb; color: #34415d; cursor: pointer; }
      .feedback-button:disabled { opacity: .6; cursor: wait; }
      .feedback-submit { width: auto; min-height: 38px; margin-top: 12px; padding: 0 14px; }
      .feedback-status { min-height: 20px; margin: 9px 0 0; color: #43516c; font-size: 13px; }
      .workspace { display: grid; grid-template-columns: 276px minmax(0, 1fr); height: 100vh; height: 100dvh; overflow: hidden; }
      .workspace.viewer-open { grid-template-columns: 276px minmax(0, 1fr) minmax(340px, 40vw); }
      .sidebar {
        position: sticky; top: 0; display: flex; flex-direction: column; gap: 18px;
        height: 100vh; padding: 20px 14px; overflow: hidden;
        border-right: 1px solid #e8ebf3; background: rgba(255,255,255,.92);
      }
      .sidebar-brand { display: flex; align-items: center; gap: 10px; padding: 0 7px; color: inherit; }
      .sidebar-brand .brand-mark { flex: 0 0 39px; }
      .sidebar-heading { color: #929bad; font-size: 10px; font-weight: 750; letter-spacing: 1px; text-transform: uppercase; }
      .sidebar-nav { display: grid; gap: 5px; }
      .sidebar-link, .new-chat-link {
        display: block; padding: 10px 11px; border: 0; border-radius: 10px;
        background: transparent; color: #58667d; font: inherit; font-size: 13px;
        text-align: left; text-decoration: none; cursor: pointer;
      }
      .sidebar-link:hover, .history-link:hover { background: #f3f4fb; text-decoration: none; }
      .new-chat-link { border: 1px solid #dedbf9; background: #f5f4ff; color: #5f55c7; font-weight: 700; }
      .history-section { min-height: 0; display: flex; flex: 1; flex-direction: column; gap: 8px; }
      .history-search-area { display: grid; gap: 6px; padding: 0 3px; }
      .history-list { overflow-y: auto; display: grid; align-content: start; gap: 4px; }
      .history-row { display: flex; align-items: center; gap: 3px; border-radius: 10px; }
      .history-link {
        min-width: 0; flex: 1; overflow: hidden; padding: 9px 10px;
        border-radius: 9px; color: #58667d; font-size: 12px;
        text-overflow: ellipsis; white-space: nowrap;
      }
      .history-row.active .history-link { background: #f0efff; color: #594fbd; font-weight: 700; }
      .history-actions { position: relative; }
      .history-actions summary { padding: 7px; color: #818ba0; cursor: pointer; list-style: none; }
      .history-actions summary::-webkit-details-marker { display: none; }
      .history-menu { position: absolute; z-index: 3; right: 0; width: 210px; padding: 10px; border: 1px solid #e4e7ef; border-radius: 12px; background: white; box-shadow: 0 12px 30px rgba(35,45,68,.14); }
      .history-menu input { width: 100%; padding: 8px; border: 1px solid #e1e5f0; border-radius: 8px; }
      .history-menu button, .danger-button { margin-top: 7px; padding: 8px 10px; border: 1px solid #e1e5f0; border-radius: 8px; background: white; color: #46536b; cursor: pointer; }
      .history-menu .danger-button { color: #b4233b; }
      .sidebar-footer { position: relative; padding-top: 12px; border-top: 1px solid #eceef4; }
      .sidebar-profile { position: relative; }
      .sidebar-profile > summary {
        display: grid; grid-template-columns: 38px minmax(0, 1fr); align-items: center;
        column-gap: 9px; min-height: 50px; padding: 6px 8px; border-radius: 10px;
        cursor: pointer; list-style: none;
      }
      .sidebar-profile > summary::-webkit-details-marker { display: none; }
      .sidebar-profile > summary:hover { background: #f6f7fb; }
      .profile-avatar {
        grid-row: 1 / 3; display: grid; width: 38px; height: 38px; place-items: center;
        border-radius: 50%; background: #e2e5f0; color: #5d6678; font-size: 12px; font-weight: 800;
      }
      .profile-name { min-width: 0; overflow: hidden; color: #2d3650; font-size: 13px; font-weight: 800; text-overflow: ellipsis; white-space: nowrap; }
      .profile-plan { color: #7d8698; font-size: 11px; }
      .profile-menu {
        position: absolute; z-index: 5; right: 0; bottom: 56px; left: 0;
        display: grid; gap: 7px; padding: 10px; border: 1px solid #e4e7ef;
        border-radius: 12px; background: white; box-shadow: 0 12px 30px rgba(35,45,68,.14);
      }
      .profile-menu form { margin: 0; }
      .profile-menu button {
        width: 100%; padding: 9px 10px; border: 1px solid #e1e5f0; border-radius: 9px;
        background: white; color: #59667d; text-align: left; cursor: pointer;
      }
      .chat-panel { min-width: 0; min-height: 0; height: 100vh; height: 100dvh; display: flex; flex-direction: column; }
      .pdf-viewer-panel { min-width: 0; min-height: 0; height: 100vh; height: 100dvh; display: flex; flex-direction: column; border-left: 1px solid #e4e7ef; background: #f5f6fa; }
      .pdf-viewer-panel[hidden] { display: none; }
      .pdf-viewer-header { min-height: 62px; display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 10px 14px; border-bottom: 1px solid #e4e7ef; background: #fff; }
      .pdf-viewer-header-actions { display: flex; flex: 0 0 auto; gap: 6px; }
      .pdf-viewer-title { min-width: 0; overflow: hidden; color: #39465f; font-size: 13px; font-weight: 750; text-overflow: ellipsis; white-space: nowrap; }
      .pdf-viewer-header button, .pdf-viewer-toolbar button, .pdf-search-form button { padding: 7px 9px; border: 1px solid #e1e5f0; border-radius: 8px; background: #fff; color: #58667d; font: inherit; font-size: 11px; cursor: pointer; }
      .pdf-viewer-toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; padding: 9px 10px; border-bottom: 1px solid #e4e7ef; background: #fff; }
      .pdf-page-control { display: flex; align-items: center; gap: 4px; color: #647087; font-size: 11px; }
      .pdf-page-control input { width: 52px; padding: 6px; border: 1px solid #e1e5f0; border-radius: 7px; color: #39465f; font: inherit; }
      .pdf-search-form { display: flex; gap: 6px; padding: 9px 10px; border-bottom: 1px solid #e4e7ef; background: #fff; }
      .pdf-search-form input { min-width: 0; flex: 1; padding: 8px 9px; border: 1px solid #e1e5f0; border-radius: 8px; color: #39465f; font: inherit; font-size: 12px; }
      .pdf-search-results { max-height: 150px; overflow-y: auto; padding: 0 10px; }
      .pdf-search-result { display: block; width: 100%; margin-top: 6px; padding: 8px; border: 1px solid #e1e5f0; border-radius: 8px; background: #fff; color: #58667d; font: inherit; font-size: 11px; text-align: left; cursor: pointer; }
      .pdf-viewer-status { min-height: 25px; padding: 5px 10px; color: #7a859a; font-size: 10px; }
      .pdf-frame-wrap { min-height: 0; flex: 1; padding: 0 8px 8px; }
      .pdf-frame-wrap iframe { width: 100%; height: 100%; border: 1px solid #e1e5f0; border-radius: 9px; background: white; }
      .pdf-viewer-panel:fullscreen { width: 100vw; height: 100vh; }
      .chat-topbar { min-height: 70px; display: flex; align-items: center; justify-content: space-between; gap: 14px; padding: 12px 26px; border-bottom: 1px solid #e8ebf3; }
      .chat-topbar h1 { margin: 0; overflow: hidden; font-size: 16px; letter-spacing: -.3px; text-overflow: ellipsis; white-space: nowrap; }
      .chat-top-actions { display: flex; align-items: center; gap: 8px; }
      .chat-top-actions button, .chat-top-actions a, .message-action {
        padding: 8px 10px; border: 1px solid #e1e5f0; border-radius: 9px;
        background: white; color: #58667d; font: inherit; font-size: 12px; cursor: pointer;
      }
      .chat-top-actions form { margin: 0; }
      .chat-main { width: min(100%, 960px); flex: 1; min-height: 0; overflow-y: auto; margin: 0 auto; padding: 28px 28px 20px; }
      .chat-empty { padding: 44px 12px 30px; text-align: center; }
      .chat-empty h2 { margin: 0 0 10px; font-size: clamp(26px, 4vw, 38px); letter-spacing: -1.3px; }
      .chat-empty p { color: #78849a; line-height: 1.6; }
      .messages { display: grid; gap: 24px; padding-bottom: 20px; }
      .message { min-width: 0; animation: rise-in .25s ease-out both; }
      .message-meta { display: flex; align-items: center; gap: 9px; margin-bottom: 8px; color: #8a94a8; font-size: 11px; }
      .message-role { color: #515f76; font-weight: 750; }
      .message-user .message-text { width: fit-content; max-width: 88%; margin-left: auto; padding: 12px 15px; border: 1px solid #e3e3f8; border-radius: 16px 16px 4px 16px; background: #f2f1ff; color: #34415d; }
      .message-assistant .message-text { padding: 1px 0; color: #34415d; }
      .markdown-body { font-size: 14px; line-height: 1.75; overflow-wrap: anywhere; }
      .markdown-body p { margin: 0 0 12px; }
      .markdown-body ul, .markdown-body ol { padding-left: 23px; }
      .markdown-body pre { max-width: 100%; overflow-x: auto; padding: 14px; border-radius: 11px; background: #171d2c; color: #edf0f7; font: 12px/1.6 Consolas, monospace; }
      .markdown-body code { padding: 2px 5px; border-radius: 5px; background: #f0f1f6; font: 12px Consolas, monospace; }
      .markdown-body pre code { padding: 0; background: transparent; color: inherit; }
      .message-controls { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 12px; }
      .message-controls form { margin: 0; }
      .message-action { padding: 6px 9px; font-size: 11px; }
      .markdown-body table { display: block; width: 100%; overflow-x: auto; margin: 12px 0; border-collapse: collapse; font-size: 13px; }
      .markdown-body th, .markdown-body td { padding: 8px 10px; border: 1px solid #e4e7ef; text-align: left; vertical-align: top; }
      .markdown-body th { background: #f4f4fb; color: #48536a; }
      .typing-indicator { display: none; align-items: center; gap: 9px; margin: 8px 0 15px; color: #7c879b; font-size: 12px; }
      .typing-indicator.visible { display: flex; }
      .typing-dots { display: inline-flex; gap: 3px; }
      .typing-dots i { width: 5px; height: 5px; border-radius: 50%; background: #7770d8; animation: pulse 1s infinite alternate; }
      .typing-dots i:nth-child(2) { animation-delay: .2s; }
      .typing-dots i:nth-child(3) { animation-delay: .4s; }
      @keyframes pulse { to { opacity: .25; transform: translateY(-2px); } }
      .chat-composer-wrap { flex: 0 0 auto; padding: 9px 20px 18px; background: #f7f8fc; }
      .chat-composer-wrap .composer { max-width: 850px; }
      .chat-overlay, .mobile-menu-button { display: none; }
      .flash-message { margin: 8px 0; color: #b4233b; font-size: 12px; }
      .sr-only { position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip: rect(0,0,0,0); white-space: nowrap; border: 0; }
      body[data-theme="dark"] { color: #e6eaf2; background: #101522; }
      body[data-theme="dark"] .sidebar, body[data-theme="dark"] .chat-topbar { border-color: #293247; background: #151c2b; }
      body[data-theme="dark"] .sidebar-link, body[data-theme="dark"] .history-link, body[data-theme="dark"] .profile-name, body[data-theme="dark"] .profile-plan, body[data-theme="dark"] .message-meta, body[data-theme="dark"] .message-assistant .message-text { color: #b4bfd2; }
      body[data-theme="dark"] .history-row.active .history-link, body[data-theme="dark"] .new-chat-link { background: #292b49; color: #d3ceff; }
      body[data-theme="dark"] .history-menu, body[data-theme="dark"] .history-menu input, body[data-theme="dark"] .profile-menu, body[data-theme="dark"] .profile-menu button, body[data-theme="dark"] .chat-top-actions button, body[data-theme="dark"] .chat-top-actions a, body[data-theme="dark"] .message-action { border-color: #354057; background: #1b2435; color: #d0d7e5; }
      body[data-theme="dark"] .history-search input, body[data-theme="dark"] .history-search button, body[data-theme="dark"] .history-search-clear { border-color: #354057; background: #1b2435; color: #d0d7e5; }
      body[data-theme="dark"] .markdown-body th { border-color: #354057; background: #252e42; color: #d0d7e5; }
      body[data-theme="dark"] .markdown-body td { border-color: #354057; }
      body[data-theme="dark"] .pdf-viewer-panel, body[data-theme="dark"] .pdf-viewer-header, body[data-theme="dark"] .pdf-viewer-toolbar, body[data-theme="dark"] .pdf-search-form { border-color: #303a50; background: #151c2b; }
      body[data-theme="dark"] .pdf-viewer-title, body[data-theme="dark"] .pdf-page-control { color: #d0d7e5; }
      body[data-theme="dark"] .pdf-viewer-header button, body[data-theme="dark"] .pdf-viewer-toolbar button, body[data-theme="dark"] .pdf-search-form button, body[data-theme="dark"] .pdf-search-form input, body[data-theme="dark"] .pdf-page-control input, body[data-theme="dark"] .pdf-search-result { border-color: #354057; background: #1b2435; color: #d0d7e5; }
      body[data-theme="dark"] .pdf-viewer-status { color: #a4afc2; }
      body[data-theme="dark"] .source-open { border-color: #454175; background: #292b49; color: #d3ceff; }
      body[data-theme="dark"] .chat-topbar h1, body[data-theme="dark"] .chat-empty h2 { color: #edf0f7; }
      body[data-theme="dark"] .message-user .message-text { border-color: #39395f; background: #252747; color: #e3e5f1; }
      body[data-theme="dark"] .composer, body[data-theme="dark"] .answer-card, body[data-theme="dark"] .source-card { border-color: #303a50; background: #171f2f; }
      body[data-theme="dark"] .composer label, body[data-theme="dark"] .composer textarea, body[data-theme="dark"] .answer-text, body[data-theme="dark"] .source-card summary { color: #d5dbea; }
      body[data-theme="dark"] .attachment-toggle, body[data-theme="dark"] .attachment-picker { border-color: #354057; background: #1b2435; color: #d0d7e5; }
      body[data-theme="dark"] .attachment-toggle:hover, body[data-theme="dark"] .attachment-toggle[aria-expanded="true"], body[data-theme="dark"] .attachment-option:hover { background: #292b49; color: #d3ceff; }
      body[data-theme="dark"] .attachment-picker-title, body[data-theme="dark"] .attachment-option span { color: #d5dbea; }
      body[data-theme="dark"] .attachment-picker-note, body[data-theme="dark"] .attachment-summary { color: #a4afc2; }
      body[data-theme="dark"] .attachment-upload-link { color: #c3bdff; }
      body[data-theme="dark"] .source-card { border-color: #303a50; background: #1b2435; }
      body[data-theme="dark"] .source-snippet, body[data-theme="dark"] .source-score, body[data-theme="dark"] .reliability-note { color: #a4afc2; }
      body[data-theme="dark"] .generation-metrics { color: #a4afc2; }
      body[data-theme="dark"] .sidebar-footer { border-color: #303a50; }
      body[data-theme="dark"] .sources-title, body[data-theme="dark"] .answer-confidence strong, body[data-theme="dark"] .feedback-form label { color: #d5dbea; }
      body[data-theme="dark"] .answer-confidence, body[data-theme="dark"] .feedback-status, body[data-theme="dark"] .chat-empty p { color: #a4afc2; }
      body[data-theme="dark"] .suggestion { border-color: #354057; background: #1b2435; color: #c1cad8; }
      body[data-theme="dark"] .chat-composer-wrap { background: linear-gradient(transparent, #101522 18%); }
      body[data-theme="dark"] .markdown-body code { background: #30394c; color: #e5e9f2; }
      body[data-theme="dark"] .feedback-button { border-color: #354057; background: #1b2435; color: #d0d7e5; }
      body[data-theme="dark"] .feedback-form select { border-color: #354057; background: #1b2435; color: #d5dbea; }
      @media (max-width: 1180px) {
        .workspace.viewer-open { grid-template-columns: 276px minmax(0, 1fr); }
        .pdf-viewer-panel { position: fixed; z-index: 25; top: 0; right: 0; width: min(48vw, 600px); box-shadow: -16px 0 35px rgba(30,40,60,.16); }
      }
      .answer-confidence {
        display: flex; align-items: center; justify-content: space-between; gap: 12px;
        margin-top: 12px; color: #69758a; font-size: 12px;
      }
      .answer-confidence strong { color: #4d5b73; font-size: 13px; font-weight: 800; }
      footer {
        padding: 18px 0 30px;
        color: #a1a8b7;
        font-size: 11px;
        text-align: center;
      }
      @keyframes rise-in {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
      }
      @media (max-width: 600px) {
        .shell { width: min(100% - 28px, 920px); }
        header { height: 70px; }
        main { padding: 55px 0 48px; }
        h1 { letter-spacing: -1.7px; }
        .intro { margin-bottom: 27px; }
        .status { padding: 7px 9px; font-size: 10px; }
        .composer { border-radius: 16px; }
        .composer-footer { align-items: flex-end; }
        .composer-actions { flex-wrap: wrap; justify-content: flex-end; }
        .composer-note { max-width: 140px; line-height: 1.5; }
        .answer-heading { padding: 15px 17px; }
        .answer-body { padding: 18px; }
      }
      @media (max-width: 760px) {
        .workspace { display: block; }
        .workspace.viewer-open { display: block; }
        .pdf-viewer-panel { left: 0; width: 100%; border-left: 0; }
        .sidebar { position: fixed; z-index: 20; left: 0; width: min(86vw, 300px); transform: translateX(-105%); transition: transform .2s ease; box-shadow: 14px 0 35px rgba(30,40,60,.13); }
        .sidebar.open { transform: translateX(0); }
        .chat-overlay.visible { position: fixed; z-index: 19; inset: 0; display: block; background: rgba(18,25,40,.35); }
        .mobile-menu-button { display: inline-flex; align-items: center; justify-content: center; width: 36px; height: 36px; border: 1px solid #e1e5f0; border-radius: 9px; background: white; color: #59667d; font-size: 18px; cursor: pointer; }
        .chat-topbar { padding: 10px 14px; }
        .chat-topbar h1 { flex: 1; font-size: 14px; }
        .chat-top-actions { gap: 5px; }
        .chat-top-actions button, .chat-top-actions a { padding: 7px; font-size: 11px; }
        .chat-main { padding: 20px 16px; }
        .chat-composer-wrap { padding: 8px 12px 12px; }
        .chat-empty { padding: 22px 6px 12px; }
        .chat-empty h2 { font-size: 27px; }
        .chat-empty p { font-size: 12px; }
        .suggestions { margin-top: 15px; }
      }
      @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { scroll-behavior: auto !important; animation-duration: .01ms !important; transition-duration: .01ms !important; }
      }
    </style>
  </head>
  <body>
    <div class="workspace">
      <aside class="sidebar" id="sidebar" aria-label="Main navigation">
        <a class="sidebar-brand" href="{{ url_for('home') }}">
          <div class="brand-mark" aria-hidden="true">D</div>
          <div class="brand-name">DocuQuery<span class="brand-caption">DOCUMENT INTELLIGENCE</span></div>
        </a>
        <form method="post" action="{{ url_for('new_chat') }}">
          <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
          <button class="new-chat-link" type="submit">+ New chat</button>
        </form>
        <nav class="sidebar-nav" aria-label="Workspace">
          <a class="sidebar-link" href="{{ url_for('dashboard') }}">My documents</a>
          <a class="sidebar-link" href="{{ url_for('dashboard') }}#upload-form">Upload documents</a>
          <a class="sidebar-link" href="{{ url_for('research_studio') }}">Research Studio</a>
          <a class="sidebar-link" href="{{ url_for('study_mode') }}">Study Mode</a>
        </nav>
        <section class="history-section" aria-label="Chat history">
          <div class="sidebar-heading">Recent conversations</div>
          <div class="history-search-area">
            <form class="history-search" method="get" action="{{ url_for('home') }}">
              {% if active_conversation %}
                <input type="hidden" name="conversation_id" value="{{ active_conversation.id }}">
              {% endif %}
              <label class="sr-only" for="conversation-search">Search conversations</label>
              <input id="conversation-search" type="search" name="q" value="{{ conversation_search }}" placeholder="Search chats">
              <button type="submit">Search</button>
            </form>
            {% if conversation_search %}
              <a class="history-search-clear" href="{{ url_for('home', conversation_id=active_conversation.id) if active_conversation else url_for('home') }}">Clear search</a>
            {% endif %}
          </div>
          <div class="history-list">
            {% for conversation in conversations %}
              <div class="history-row{% if active_conversation and active_conversation.id == conversation.id %} active{% endif %}">
                <a class="history-link" href="{{ url_for('home', conversation_id=conversation.id) }}" title="{{ conversation.title }}">{{ conversation.title }}</a>
                <details class="history-actions">
                  <summary aria-label="Conversation actions">•••</summary>
                  <div class="history-menu">
                    <form method="post" action="{{ url_for('rename_chat', conversation_id=conversation.id) }}">
                      <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
                      <label class="sr-only" for="rename-{{ conversation.id }}">Rename conversation</label>
                      <input id="rename-{{ conversation.id }}" name="title" value="{{ conversation.title }}" maxlength="120" required>
                      <button type="submit">Rename</button>
                    </form>
                    <form class="delete-conversation" method="post" action="{{ url_for('delete_chat', conversation_id=conversation.id) }}">
                      <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
                      <button class="danger-button" type="submit">Delete chat</button>
                    </form>
                  </div>
                </details>
              </div>
            {% else %}
              <p class="sidebar-heading">{{ "No matching conversations" if conversation_search else "No conversations yet" }}</p>
            {% endfor %}
          </div>
        </section>
        <div class="sidebar-footer">
          <details class="sidebar-profile">
            <summary aria-label="Open account menu">
              <span class="profile-avatar">{{ current_user.display_name[:2]|upper }}</span>
              <span class="profile-name">{{ current_user.display_name }}</span>
              <span class="profile-plan">Free</span>
            </summary>
            <div class="profile-menu">
              <button type="button" id="theme-toggle">Settings · theme: light</button>
              <form method="post" action="{{ url_for('logout') }}">
                <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
                <button type="submit">Log out</button>
              </form>
            </div>
          </details>
        </div>
      </aside>
      <button class="chat-overlay" id="chat-overlay" type="button" aria-label="Close navigation"></button>
      <section class="chat-panel">
        <div class="chat-topbar">
          <button class="mobile-menu-button" type="button" id="mobile-menu" aria-label="Open navigation" aria-expanded="false">☰</button>
          <h1>{{ active_conversation.title if active_conversation else "New chat" }}</h1>
          <div class="chat-top-actions">
            {% if active_conversation %}
              <form method="post" action="{{ url_for('clear_chat', conversation_id=active_conversation.id) }}">
                <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
                <button type="submit">Clear chat</button>
              </form>
            {% endif %}
            <a href="{{ url_for('dashboard') }}">Documents</a>
          </div>
        </div>
        <main class="chat-main">
          {% with notices = get_flashed_messages(with_categories=true) %}
            {% for category, notice in notices %}
              <p class="flash-message {{ category }}">{{ notice }}</p>
            {% endfor %}
          {% endwith %}
          {% if messages %}
            <section class="messages" aria-label="Conversation messages">
              {% for message in messages %}
                <article class="message message-{{ message.role }}">
                  <div class="message-meta">
                    <span class="message-role">{{ "You" if message.role == "user" else "DocuQuery" }}</span>
                    <time class="message-time" datetime="{{ message.created_at }}">{{ message.created_at }}</time>
                  </div>
                  <div class="message-text markdown-body" data-markdown="{{ message.content }}">{{ message.content }}</div>
                  {% if message.role == "assistant" %}
                    {% if message.reliability %}
                      <div class="answer-confidence" aria-label="Answer confidence">
                        <span>Confidence</span>
                        <strong>{{ message.reliability.score }}%</strong>
                      </div>
                    {% endif %}
                    {% if message.reliability and message.reliability.get("generation_metadata") %}
                      {% set generation = message.reliability.generation_metadata %}
                      <details class="generation-metrics">
                        <summary>Generation details · {{ generation.provider or "Provider unavailable" }}{% if generation.model %} / {{ generation.model }}{% endif %}</summary>
                        <p>
                          {% if generation.response_time_ms is not none %}Response time: {{ "%.1f"|format(generation.response_time_ms / 1000) }} s{% endif %}
                          {% if generation.temperature is not none %} · Temperature: {{ generation.temperature }}{% endif %}
                          {% if generation.max_output_tokens is not none %} · Output limit: {{ generation.max_output_tokens }} tokens{% endif %}
                          {% if generation.streaming %} · Groq streaming API{% endif %}
                        </p>
                        <p>
                          {% if generation.input_tokens is not none and generation.output_tokens is not none %}
                            Tokens: {{ generation.input_tokens }} input / {{ generation.output_tokens }} output{% if generation.total_tokens is not none %} / {{ generation.total_tokens }} total{% endif %}
                            {% if generation.tokens_per_second is not none %} · {{ generation.tokens_per_second }} output tokens/s{% endif %}
                          {% elif generation.streaming %}
                            Token usage is not reported by the installed Groq streaming integration.
                          {% else %}
                            Token usage was not returned by the provider.
                          {% endif %}
                        </p>
                      </details>
                    {% endif %}
                    {% if message.sources %}
                      <section class="sources" aria-label="Retrieved document sources">
                        <p class="sources-title">Sources from your uploaded documents</p>
                        {% for source in message.sources %}
                          <details class="source-card">
                            <summary>[{{ source.reference }}] {{ source.document_name }}{% if source.page_number %} · page {{ source.page_number }}{% endif %} · {{ source.chunk_reference }}</summary>
                            <blockquote class="source-snippet">{{ source.snippet }}</blockquote>
                            {% if source.retrieval_score is not none %}
                              <span class="source-score">Pinecone retrieval score: {{ "%.4f"|format(source.retrieval_score) }} (vector-store score, not answer confidence)</span>
                            {% endif %}
                            {% if source.preview_url %}
                              <button class="source-open" type="button" data-pdf-url="{{ source.preview_url }}" data-search-url="{{ source.search_url }}" data-pdf-page="{{ source.page_number or 1 }}" data-pdf-name="{{ source.document_name }}">Open PDF source</button>
                            {% endif %}
                          </details>
                        {% endfor %}
                      </section>
                    {% endif %}
                    {% if message.reliability and message.reliability.get("retrieval_trace") %}
                      {% set trace = message.reliability.retrieval_trace %}
                      <details class="retrieval-debug">
                        <summary>Retrieval debugging · {{ trace.method|replace("_", " ") }}</summary>
                        <div class="retrieval-debug-body">
                          <p><strong>Original query:</strong> {{ trace.original_query }}</p>
                          <p><strong>Context-augmented query:</strong> {{ trace.rewritten_query }}</p>
                          <p>Semantic candidates: {{ trace.semantic_candidate_count }} · BM25 candidates: {{ trace.keyword_candidate_count }} · Candidate pool: {{ trace.candidate_count }}</p>
                          {% if trace.rerank_method %}
                            <p><strong>Reranking:</strong> Reciprocal Rank Fusion (RRF score is based on rank, not a vector similarity score).</p>
                          {% endif %}
                          {% if trace.reranked_results %}
                            <ol class="retrieval-debug-results">
                              {% for result in trace.reranked_results %}
                                <li>
                                  <strong>[{{ result.reference }}] {{ result.document_name }}{% if result.page_number %}, page {{ result.page_number }}{% endif %}</strong>
                                  · chunk {{ result.chunk_reference }}
                                  {% if result.semantic_score is not none %}· Pinecone score {{ "%.4f"|format(result.semantic_score) }}{% endif %}
                                  {% if result.keyword_score is not none %}· BM25 {{ "%.4f"|format(result.keyword_score) }}{% endif %}
                                  {% if result.rerank_score is not none %}· RRF {{ "%.6f"|format(result.rerank_score) }}{% endif %}
                                  <blockquote>{{ result.snippet }}</blockquote>
                                </li>
                              {% endfor %}
                            </ol>
                          {% endif %}
                          <p><strong>Final context sent to the model:</strong></p>
                          <pre>{{ trace.final_context }}</pre>
                        </div>
                      </details>
                    {% endif %}
                    <div class="message-controls">
                      <button class="message-action copy-answer" type="button" data-copy="{{ message.content }}">Copy</button>
                      {% if active_conversation %}
                        <form method="post" action="{{ url_for('regenerate_answer', conversation_id=active_conversation.id, message_id=message.id) }}">
                          <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
                          <button class="message-action" type="submit">Regenerate</button>
                        </form>
                      {% endif %}
                    </div>
                    {% if message.feedback %}
                      <p class="feedback-status">Feedback saved: {{ "helpful" if message.feedback.rating == "up" else "not helpful" }}.</p>
                    {% else %}
                      <form class="feedback-form" data-feedback-form action="{{ url_for('submit_feedback') }}" method="post">
                        <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
                        <input type="hidden" name="message_id" value="{{ message.id }}">
                        <input type="hidden" name="rating" value="">
                        <label for="feedback-comment-{{ message.id }}">Was this answer helpful?</label>
                        <textarea id="feedback-comment-{{ message.id }}" name="comment" maxlength="2000" placeholder="Optional feedback"></textarea>
                        <div class="feedback-actions">
                          <button class="feedback-button" type="button" data-rating="up">Helpful</button>
                          <button class="feedback-button" type="button" data-rating="down">Not helpful</button>
                        </div>
                        <div class="feedback-reason" hidden>
                          <label for="feedback-reason-{{ message.id }}">What went wrong?</label>
                          <select id="feedback-reason-{{ message.id }}" name="reason">
                            <option value="">Choose an issue</option>
                            {% for reason, label in feedback_reason_labels.items() %}
                              <option value="{{ reason }}">{{ label }}</option>
                            {% endfor %}
                          </select>
                        </div>
                        <button class="button feedback-submit" type="submit" hidden>Submit feedback</button>
                        <p class="feedback-status" role="status" aria-live="polite"></p>
                      </form>
                    {% endif %}
                  {% else %}
                    <div class="message-controls">
                      <button class="message-action edit-question" type="button" data-edit-message="{{ message.id }}" data-question="{{ message.content }}">Edit question</button>
                    </div>
                  {% endif %}
                </article>
              {% endfor %}
            </section>
            {% if document_questions %}
              <section class="suggestions" aria-label="Suggested questions from selected documents">
                <p class="suggestions-label">Questions suggested from your documents</p>
                <div class="suggestion-list">
                  {% for question in document_questions %}
                    <button class="suggestion" type="button" data-question="{{ question }}">{{ question }}</button>
                  {% endfor %}
                </div>
              </section>
            {% endif %}
          {% else %}
            <section class="chat-empty">
              <div class="eyebrow">Your documents, understood</div>
              <h2>Ask anything about<br><span>your document library.</span></h2>
              <p>Answers are grounded in your uploaded documents and include source references.</p>
              <section class="suggestions" aria-label="Suggested questions">
                <p class="suggestions-label">Try asking</p>
                <div class="suggestion-list">
                  {% if document_questions %}
                    {% for question in document_questions %}
                      <button class="suggestion" type="button" data-question="{{ question }}">{{ question }}</button>
                    {% endfor %}
                  {% else %}
                    <button class="suggestion" type="button" data-question="Summarize the key points in my documents">Summarize key points</button>
                    <button class="suggestion" type="button" data-question="Explain a topic covered in my documents simply">Explain a document topic</button>
                    <button class="suggestion" type="button" data-question="What do my documents say about this topic?">Find a topic in my documents</button>
                  {% endif %}
                </div>
              </section>
            </section>
          {% endif %}
        </main>
        <div class="typing-indicator" id="typing-indicator"><span class="typing-dots"><i></i><i></i><i></i></span>Searching your documents and preparing an answer...</div>
        <div class="chat-composer-wrap">
          <form class="composer" method="post" id="question-form">
            <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
            <input type="hidden" name="conversation_id" value="{{ active_conversation.id if active_conversation else '' }}">
            <input type="hidden" name="edit_message_id" id="edit-message-id" value="">
            <label for="question">Message DocuQuery</label>
            {% if not llm_configured %}
              <p class="model-notice">Configure GROQ_API_KEY in the server environment to enable document answers.</p>
            {% endif %}
            <textarea id="question" name="question" placeholder="Ask about your documents..." required>{{ question_prefill }}</textarea>
            <div class="composer-footer">
              <div class="attachment-control">
                <button
                  class="attachment-toggle"
                  type="button"
                  id="attachment-toggle"
                  aria-label="Add documents to chat"
                  aria-controls="attachment-picker"
                  aria-expanded="false"
                  title="Add documents"
                >
                  <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                    <path d="M12 5v14M5 12h14" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
                  </svg>
                </button>
                <span class="attachment-summary" id="attachment-summary" aria-live="polite">All documents</span>
                <div class="attachment-picker" id="attachment-picker" aria-label="Choose documents to search" hidden>
                  <p class="attachment-picker-title">Add documents</p>
                  <p class="attachment-picker-note">Choose documents to limit this question. With none selected, answers can search your full library.</p>
                  {% if available_documents %}
                    <div class="attachment-options">
                      {% for document in available_documents %}
                        <label class="attachment-option" for="chat-document-{{ document.id }}">
                          <input
                            type="checkbox"
                            name="document_ids"
                            id="chat-document-{{ document.id }}"
                            value="{{ document.id }}"
                            {% if document.id in selected_document_ids %}checked{% endif %}
                          >
                          <span>{{ document.original_name }}</span>
                        </label>
                      {% endfor %}
                    </div>
                  {% else %}
                    <p class="attachment-picker-note">No ready documents yet. Upload a file to start asking questions.</p>
                  {% endif %}
                  <a class="attachment-upload-link" href="{{ url_for('dashboard') }}#upload-form">Upload documents</a>
                </div>
              </div>
              <div class="composer-actions">
                <button class="message-action" type="button" id="cancel-edit" hidden>Cancel edit</button>
                <button class="ask-button" type="submit" id="ask-button" {% if not llm_configured %}disabled{% endif %}><span id="button-label">Send</span></button>
              </div>
            </div>
          </form>
        </div>
      </section>
      <aside class="pdf-viewer-panel" id="pdf-viewer-panel" aria-label="PDF source viewer" hidden>
        <div class="pdf-viewer-header">
          <span class="pdf-viewer-title" id="pdf-viewer-title">PDF source preview</span>
          <div class="pdf-viewer-header-actions">
            <button type="button" id="pdf-fullscreen">Full screen</button>
            <button type="button" id="pdf-viewer-close" aria-label="Close PDF viewer">Close</button>
          </div>
        </div>
        <div class="pdf-viewer-toolbar" aria-label="PDF page and zoom controls">
          <button type="button" id="pdf-page-previous" aria-label="Previous page">Previous</button>
          <label class="pdf-page-control" for="pdf-page-number">
            Page <input id="pdf-page-number" type="number" min="1" value="1">
            <span id="pdf-page-count">of ?</span>
          </label>
          <button type="button" id="pdf-page-next" aria-label="Next page">Next</button>
          <button type="button" id="pdf-zoom-out" aria-label="Zoom out">−</button>
          <span id="pdf-zoom-level">100%</span>
          <button type="button" id="pdf-zoom-in" aria-label="Zoom in">+</button>
        </div>
        <form class="pdf-search-form" id="pdf-search-form">
          <label class="sr-only" for="pdf-search-query">Search inside this PDF</label>
          <input id="pdf-search-query" type="search" maxlength="200" placeholder="Search inside this PDF">
          <button type="submit">Search</button>
        </form>
        <div class="pdf-search-results" id="pdf-search-results" aria-label="PDF search results"></div>
        <p class="pdf-viewer-status" id="pdf-viewer-status" role="status" aria-live="polite">Search results navigate to the matching page; embedded passage highlighting is unavailable.</p>
        <div class="pdf-frame-wrap">
          <iframe id="pdf-frame" title="PDF document preview" src="about:blank"></iframe>
        </div>
      </aside>
    </div>
    <script>
      const questionInput = document.getElementById("question");
      document.querySelectorAll("[data-question]").forEach((button) => {
        button.addEventListener("click", () => {
          questionInput.value = button.dataset.question;
          questionInput.focus();
        });
      });
      const editMessageInput = document.getElementById("edit-message-id");
      const cancelEditButton = document.getElementById("cancel-edit");
      const sendLabel = document.getElementById("button-label");
      const attachmentToggle = document.getElementById("attachment-toggle");
      const attachmentPicker = document.getElementById("attachment-picker");
      const attachmentSummary = document.getElementById("attachment-summary");
      const attachedDocumentInputs = attachmentPicker.querySelectorAll(
        'input[name="document_ids"]'
      );
      const updateAttachmentSummary = () => {
        const count = [...attachedDocumentInputs].filter((input) => input.checked).length;
        attachmentSummary.textContent = count
          ? count + " document" + (count === 1 ? "" : "s") + " attached"
          : "All documents";
      };
      attachmentToggle.addEventListener("click", () => {
        const opening = attachmentPicker.hidden;
        attachmentPicker.hidden = !opening;
        attachmentToggle.setAttribute("aria-expanded", String(opening));
      });
      attachedDocumentInputs.forEach((input) => {
        input.addEventListener("change", updateAttachmentSummary);
      });
      document.addEventListener("keydown", (event) => {
        if (event.key === "Escape" && !attachmentPicker.hidden) {
          attachmentPicker.hidden = true;
          attachmentToggle.setAttribute("aria-expanded", "false");
          attachmentToggle.focus();
        }
      });
      updateAttachmentSummary();
      document.querySelectorAll(".edit-question").forEach((button) => {
        button.addEventListener("click", () => {
          editMessageInput.value = button.dataset.editMessage;
          questionInput.value = button.dataset.question;
          sendLabel.textContent = "Update answer";
          cancelEditButton.hidden = false;
          questionInput.focus();
          questionInput.scrollIntoView({ behavior: "smooth", block: "center" });
        });
      });
      cancelEditButton.addEventListener("click", () => {
        editMessageInput.value = "";
        questionInput.value = "";
        sendLabel.textContent = "Send";
        cancelEditButton.hidden = true;
        questionInput.focus();
      });
      document.getElementById("question-form").addEventListener("submit", (event) => {
        if (
          editMessageInput.value &&
          !window.confirm(
            "Editing this question replaces its answer and removes all later messages. Continue?"
          )
        ) {
          event.preventDefault();
          return;
        }
        document.getElementById("ask-button").disabled = true;
        document.getElementById("button-label").textContent = "Thinking...";
        document.getElementById("typing-indicator").classList.add("visible");
      });
      document.querySelectorAll('form[action*="/regenerate/"]').forEach((form) => {
        form.addEventListener("submit", () => {
          form.querySelector("button").disabled = true;
          form.querySelector("button").textContent = "Regenerating...";
          document.getElementById("typing-indicator").classList.add("visible");
        });
      });
      document.querySelectorAll(".delete-conversation").forEach((form) => {
        form.addEventListener("submit", (event) => {
          if (!window.confirm("Delete this conversation and its messages?")) event.preventDefault();
        });
      });
      document.querySelectorAll("[data-feedback-form]").forEach((form) => {
        const status = form.querySelector(".feedback-status");
        const reasonPanel = form.querySelector(".feedback-reason");
        const reasonSelect = form.querySelector('[name="reason"]');
        const submitButton = form.querySelector(".feedback-submit");
        form.querySelectorAll("[data-rating]").forEach((button) => {
          button.addEventListener("click", () => {
            form.querySelector('[name="rating"]').value = button.dataset.rating;
            const isNegative = button.dataset.rating === "down";
            reasonPanel.hidden = !isNegative;
            reasonSelect.required = isNegative;
            if (!isNegative) reasonSelect.value = "";
            submitButton.hidden = false;
            status.textContent = isNegative
              ? "Choose an issue category, then submit your feedback."
              : "Ready to submit your feedback.";
          });
        });
        form.addEventListener("submit", async (event) => {
          event.preventDefault();
          if (!form.querySelector('[name="rating"]').value) {
            status.textContent = "Choose whether this answer was helpful first.";
            return;
          }
          status.textContent = "Submitting feedback...";
          form.querySelectorAll("button").forEach((item) => { item.disabled = true; });
          try {
            const response = await fetch(form.action, {
              method: "POST",
              body: new FormData(form),
              headers: { "Accept": "application/json" }
            });
            const result = await response.json();
            if (!response.ok) throw new Error(result.error || "Feedback could not be saved.");
            status.textContent = result.message;
          } catch (error) {
            status.textContent = "Feedback was not saved: " + error.message;
            form.querySelectorAll("button").forEach((item) => { item.disabled = false; });
          }
        });
      });
      document.querySelectorAll(".copy-answer").forEach((button) => {
        button.addEventListener("click", async () => {
          try {
            await navigator.clipboard.writeText(button.dataset.copy);
            button.textContent = "Copied";
          } catch (error) {
            button.textContent = "Copy failed";
            button.title = "Clipboard access failed: " + error.message;
          }
        });
      });
      function renderInlineMarkdown(text, parent) {
        const tokenPattern = /(`[^`]+`|\\*\\*[^*]+\\*\\*|__[^_]+__|\\*[^*]+\\*|_[^_]+_)/g;
        let last = 0;
        for (const match of text.matchAll(tokenPattern)) {
          parent.appendChild(document.createTextNode(text.slice(last, match.index)));
          const token = match[0];
          const tag = token.startsWith("`") ? "code" :
            (token.startsWith("**") || token.startsWith("__") ? "strong" : "em");
          const element = document.createElement(tag);
          element.textContent = token.slice(tag === "code" ? 1 : 2, token.length - (tag === "code" ? 1 : 2));
          parent.appendChild(element);
          last = match.index + token.length;
        }
        parent.appendChild(document.createTextNode(text.slice(last)));
      }
      function renderMarkdown(text, target) {
        const lines = text.split("\\n");
        let paragraph = [];
        let list = null;
        let codeLines = null;
        const parseTableRow = (line) => {
          let value = line.trim();
          if (value.startsWith("|")) value = value.slice(1);
          if (value.endsWith("|")) value = value.slice(0, -1);
          const cells = [];
          let cell = "";
          for (let index = 0; index < value.length; index += 1) {
            if (value[index] === "\\\\" && value[index + 1] === "|") {
              cell += "|";
              index += 1;
            } else if (value[index] === "|") {
              cells.push(cell.trim());
              cell = "";
            } else {
              cell += value[index];
            }
          }
          cells.push(cell.trim());
          return cells;
        };
        const isTableSeparator = (line) => parseTableRow(line).every(
          (cell) => /^:?-{3,}:?$/.test(cell)
        );
        const appendTable = (header, rows) => {
          const table = document.createElement("table");
          const thead = document.createElement("thead");
          const headerRow = document.createElement("tr");
          header.forEach((value) => {
            const cell = document.createElement("th");
            renderInlineMarkdown(value, cell);
            headerRow.appendChild(cell);
          });
          thead.appendChild(headerRow);
          table.appendChild(thead);
          const tbody = document.createElement("tbody");
          rows.forEach((row) => {
            const tableRow = document.createElement("tr");
            header.forEach((_value, index) => {
              const cell = document.createElement("td");
              renderInlineMarkdown(row[index] || "", cell);
              tableRow.appendChild(cell);
            });
            tbody.appendChild(tableRow);
          });
          table.appendChild(tbody);
          target.appendChild(table);
        };
        const flushParagraph = () => {
          if (!paragraph.length) return;
          const element = document.createElement("p");
          renderInlineMarkdown(paragraph.join(" "), element);
          target.appendChild(element);
          paragraph = [];
        };
        const closeList = () => { list = null; };
        for (let index = 0; index < lines.length; index += 1) {
          const line = lines[index];
          if (line.trim().startsWith("```")) {
            flushParagraph();
            closeList();
            if (codeLines === null) codeLines = [];
            else {
              const pre = document.createElement("pre");
              const code = document.createElement("code");
              code.textContent = codeLines.join("\\n");
              pre.appendChild(code);
              target.appendChild(pre);
              codeLines = null;
            }
            continue;
          }
          if (codeLines !== null) { codeLines.push(line); continue; }
          if (!line.trim()) { flushParagraph(); closeList(); continue; }
          if (
            line.includes("|") &&
            index + 1 < lines.length &&
            isTableSeparator(lines[index + 1])
          ) {
            flushParagraph();
            closeList();
            const header = parseTableRow(line);
            const rows = [];
            index += 2;
            while (index < lines.length && lines[index].includes("|")) {
              rows.push(parseTableRow(lines[index]));
              index += 1;
            }
            appendTable(header, rows);
            index -= 1;
            continue;
          }
          const heading = line.match(/^(#{1,3})\\s+(.+)$/);
          const item = line.match(/^\\s*([-*]|\\d+\\.)\\s+(.+)$/);
          if (heading) {
            flushParagraph(); closeList();
            const element = document.createElement("h" + heading[1].length);
            renderInlineMarkdown(heading[2], element);
            target.appendChild(element);
          } else if (item) {
            flushParagraph();
            const tag = /^\\d/.test(item[1]) ? "ol" : "ul";
            if (!list || list.tagName.toLowerCase() !== tag) {
              closeList();
              list = document.createElement(tag);
              target.appendChild(list);
            }
            const element = document.createElement("li");
            renderInlineMarkdown(item[2], element);
            list.appendChild(element);
          } else {
            closeList();
            paragraph.push(line.trim());
          }
        }
        if (codeLines !== null) {
          const pre = document.createElement("pre");
          const code = document.createElement("code");
          code.textContent = codeLines.join("\\n");
          pre.appendChild(code);
          target.appendChild(pre);
        }
        flushParagraph();
      }
      document.querySelectorAll("[data-markdown]").forEach((element) => {
        const markdown = element.dataset.markdown;
        element.replaceChildren();
        renderMarkdown(markdown, element);
      });
      document.querySelectorAll(".message-time").forEach((element) => {
        const date = new Date(element.dateTime);
        if (!Number.isNaN(date.getTime())) element.textContent = date.toLocaleString();
      });
      if (document.querySelector(".messages")) {
        const chatMain = document.querySelector(".chat-main");
        chatMain.scrollTop = chatMain.scrollHeight;
      }
      const themeButton = document.getElementById("theme-toggle");
      const savedTheme = localStorage.getItem("docuquery-theme") || "light";
      document.body.dataset.theme = savedTheme;
      const updateThemeButton = () => {
        themeButton.textContent = "Settings · theme: " + document.body.dataset.theme;
      };
      updateThemeButton();
      themeButton.addEventListener("click", () => {
        document.body.dataset.theme = document.body.dataset.theme === "light" ? "dark" : "light";
        localStorage.setItem("docuquery-theme", document.body.dataset.theme);
        updateThemeButton();
      });
      const sidebar = document.getElementById("sidebar");
      const menuButton = document.getElementById("mobile-menu");
      const overlay = document.getElementById("chat-overlay");
      const closeSidebar = () => {
        sidebar.classList.remove("open");
        overlay.classList.remove("visible");
        menuButton.setAttribute("aria-expanded", "false");
      };
      menuButton.addEventListener("click", () => {
        const opening = !sidebar.classList.contains("open");
        sidebar.classList.toggle("open", opening);
        overlay.classList.toggle("visible", opening);
        menuButton.setAttribute("aria-expanded", String(opening));
      });
      overlay.addEventListener("click", closeSidebar);
      const workspace = document.querySelector(".workspace");
      const pdfPanel = document.getElementById("pdf-viewer-panel");
      const pdfFrame = document.getElementById("pdf-frame");
      const pdfPageInput = document.getElementById("pdf-page-number");
      const pdfPageCount = document.getElementById("pdf-page-count");
      const pdfStatus = document.getElementById("pdf-viewer-status");
      const pdfResults = document.getElementById("pdf-search-results");
      let activePdf = null;
      let activePage = 1;
      let pageCount = 0;
      let zoomLevel = 100;
      const updatePdfPage = () => {
        if (!activePdf) return;
        const upperPage = pageCount || Number.MAX_SAFE_INTEGER;
        activePage = Math.max(1, Math.min(upperPage, Number(activePage) || 1));
        pdfPageInput.value = String(activePage);
        pdfPageCount.textContent = "of " + (pageCount || "?");
        pdfPageInput.max = pageCount ? String(pageCount) : "";
        document.getElementById("pdf-page-previous").disabled = activePage <= 1;
        document.getElementById("pdf-page-next").disabled =
          Boolean(pageCount) && activePage >= pageCount;
        document.getElementById("pdf-zoom-level").textContent = zoomLevel + "%";
        pdfFrame.src =
          activePdf.previewUrl + "#page=" + activePage + "&zoom=" + zoomLevel;
      };
      const setPdfPage = (page) => {
        activePage = Number.parseInt(page, 10);
        if (!Number.isFinite(activePage)) return;
        updatePdfPage();
      };
      const updatePdfInfo = (data) => {
        pageCount = Number(data.page_count) || 0;
        if (pageCount && activePage > pageCount) activePage = pageCount;
        updatePdfPage();
      };
      document.querySelectorAll("[data-pdf-url]").forEach((button) => {
        button.addEventListener("click", async () => {
          activePdf = {
            previewUrl: button.dataset.pdfUrl,
            searchUrl: button.dataset.searchUrl,
            name: button.dataset.pdfName
          };
          const openedPdf = activePdf;
          activePage = Number.parseInt(button.dataset.pdfPage, 10) || 1;
          pageCount = 0;
          zoomLevel = 100;
          pdfPanel.hidden = false;
          workspace.classList.add("viewer-open");
          document.getElementById("pdf-viewer-title").textContent = activePdf.name;
          pdfResults.replaceChildren();
          pdfStatus.textContent = "Opening page " + activePage + "...";
          updatePdfPage();
          try {
            const response = await fetch(openedPdf.searchUrl, {
              headers: { "Accept": "application/json" }
            });
            const data = await response.json();
            if (activePdf !== openedPdf) return;
            if (!response.ok) throw new Error(data.error || "PDF details could not be loaded.");
            updatePdfInfo(data);
            pdfStatus.textContent =
              "Page " + activePage + " of " + pageCount +
              ". Passage highlighting is not available in the embedded viewer.";
          } catch (error) {
            pdfStatus.textContent = "PDF details could not be loaded: " + error.message;
          }
        });
      });
      document.getElementById("pdf-page-previous").addEventListener("click", () => {
        setPdfPage(activePage - 1);
      });
      document.getElementById("pdf-page-next").addEventListener("click", () => {
        setPdfPage(activePage + 1);
      });
      pdfPageInput.addEventListener("change", () => setPdfPage(pdfPageInput.value));
      document.getElementById("pdf-zoom-out").addEventListener("click", () => {
        zoomLevel = Math.max(50, zoomLevel - 25);
        updatePdfPage();
      });
      document.getElementById("pdf-zoom-in").addEventListener("click", () => {
        zoomLevel = Math.min(200, zoomLevel + 25);
        updatePdfPage();
      });
      document.getElementById("pdf-viewer-close").addEventListener("click", () => {
        pdfPanel.hidden = true;
        workspace.classList.remove("viewer-open");
        pdfFrame.src = "about:blank";
        activePdf = null;
      });
      document.getElementById("pdf-fullscreen").addEventListener("click", async () => {
        try {
          if (document.fullscreenElement) await document.exitFullscreen();
          else await pdfPanel.requestFullscreen();
        } catch (error) {
          pdfStatus.textContent = "Full-screen mode could not be opened: " + error.message;
        }
      });
      document.getElementById("pdf-search-form").addEventListener("submit", async (event) => {
        event.preventDefault();
        if (!activePdf) return;
        const query = document.getElementById("pdf-search-query").value.trim();
        pdfResults.replaceChildren();
        if (!query) {
          pdfStatus.textContent = "Enter text to search this PDF.";
          return;
        }
        pdfStatus.textContent = "Searching extracted PDF text...";
        const searchedPdf = activePdf;
        const searchButton = event.currentTarget.querySelector("button");
        searchButton.disabled = true;
        try {
          const response = await fetch(
            searchedPdf.searchUrl + "?q=" + encodeURIComponent(query),
            { headers: { "Accept": "application/json" } }
          );
          const data = await response.json();
          if (activePdf !== searchedPdf) return;
          if (!response.ok) throw new Error(data.error || "PDF search failed.");
          updatePdfInfo(data);
          if (!data.results.length) {
            pdfStatus.textContent = "No matching text was found in this PDF.";
            return;
          }
          data.results.forEach((result) => {
            const button = document.createElement("button");
            button.type = "button";
            button.className = "pdf-search-result";
            button.textContent = "Page " + result.page_number + " · " + result.snippet;
            button.addEventListener("click", () => {
              setPdfPage(result.page_number);
              pdfStatus.textContent =
                "Showing page " + result.page_number +
                ". Passage highlighting is not available in the embedded viewer.";
            });
            pdfResults.appendChild(button);
          });
          pdfStatus.textContent =
            data.truncated
              ? "Showing the first " + data.results.length + " matching pages."
              : data.results.length + " matching page(s) found.";
        } catch (error) {
          pdfStatus.textContent = "PDF search failed: " + error.message;
        } finally {
          searchButton.disabled = false;
        }
      });
    </script>
  </body>
</html>
"""


def create_app():
    application = Flask(__name__)
    application.config["SECRET_KEY"] = config.SECRET_KEY
    application.config["SESSION_COOKIE_HTTPONLY"] = True
    application.config["SESSION_COOKIE_SAMESITE"] = "Lax"
    application.config["SESSION_COOKIE_SECURE"] = config.SESSION_COOKIE_SECURE
    application.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=7)
    application.config["MAX_CONTENT_LENGTH"] = (
        config.MAX_UPLOAD_SIZE_BYTES + config.UPLOAD_REQUEST_OVERHEAD_BYTES
    )
    init_db()
    bootstrap_admin()

    @application.before_request
    def _load_user():
        load_request_user()

    @application.after_request
    def _security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        if request.is_secure:
            response.headers["Strict-Transport-Security"] = "max-age=31536000"
        return response

    @application.context_processor
    def _inject_auth():
        return {"csrf_token": csrf_token(), "current_user": getattr(g, "user", None)}

    @application.errorhandler(403)
    def _forbidden(_error):
        return render_template("403.html"), 403

    @application.errorhandler(413)
    def _request_too_large(_error):
        maximum_megabytes = config.MAX_UPLOAD_SIZE_BYTES / (1024 * 1024)
        message = (
            "The upload request is too large. Upload files one at a time; "
            "each file can be up to {} MB.".format(int(maximum_megabytes))
        )
        if request.accept_mimetypes.best == "application/json":
            return jsonify(error=message), 413
        flash(message, "error")
        return redirect(url_for("dashboard"))

    def _reject_bad_csrf():
        abort(400, "The form expired. Refresh the page and try again.")

    def render_chat(conversation_id=None, question_prefill="", search_query=""):
        active_conversation = None
        messages = []
        selected_document_ids = []
        available_documents = list_ready_documents_for_user(g.user["id"])
        if conversation_id is not None:
            active_conversation = get_conversation_for_user(
                g.user["id"], conversation_id
            )
            if active_conversation is None:
                abort(404)
            selected_document_ids = json.loads(
                active_conversation["selected_document_ids_json"]
            )
            messages = list_messages_for_user(g.user["id"], conversation_id)
            for message in messages:
                message["sources"] = (
                    json.loads(message["sources_json"])
                    if message["sources_json"]
                    else []
                )
                message["reliability"] = (
                    json.loads(message["confidence_json"])
                    if message["confidence_json"]
                    else None
                )
                if message["reliability"]:
                    message["reliability"].setdefault(
                        "retrieved_chunk_count", len(message["sources"])
                    )
                message["feedback"] = (
                    get_feedback_for_user_message(g.user["id"], message["id"])
                    if message["role"] == "assistant"
                    else None
                )
            source_document_ids = {
                source.get("document_id")
                for message in messages
                for source in message["sources"]
                if isinstance(source.get("document_id"), int)
                and not isinstance(source.get("document_id"), bool)
                and source["document_id"] > 0
            }
            preview_urls = {}
            for document_id in source_document_ids:
                document = get_document_for_user(g.user["id"], document_id)
                if document and document["file_type"] == "pdf":
                    preview_urls[document_id] = (
                        url_for("preview_document", document_id=document_id),
                        url_for("search_pdf", document_id=document_id),
                    )
            for message in messages:
                for source in message["sources"]:
                    urls = preview_urls.get(source.get("document_id"))
                    if urls:
                        source["preview_url"], source["search_url"] = urls
        selected_ids = set(selected_document_ids)
        document_questions = []
        for document in available_documents:
            if selected_ids and document["id"] not in selected_ids:
                    continue
            if not document["insights_json"]:
                    continue
            insights = json.loads(document["insights_json"])
            for question in insights["suggested_questions"]:
                    if question not in document_questions:
                        document_questions.append(question)
                    if len(document_questions) == 6:
                        break
            if len(document_questions) == 6:
                    break
        return render_template_string(
            PAGE,
            conversations=list_conversations_for_user(
                g.user["id"], search_query
            ),
            active_conversation=active_conversation,
            messages=messages,
            question_prefill=question_prefill,
            conversation_search=search_query,
            available_documents=available_documents,
            selected_document_ids=selected_document_ids,
            document_questions=document_questions,
            llm_configured=bool(config.GROQ_API_KEY),
            feedback_reason_labels=FEEDBACK_REASON_LABELS,
        )

    @application.route("/", methods=["GET", "POST"])
    @login_required
    def home():
        conversation_id = None
        question_prefill = ""

        if request.method == "POST":
            if not validate_csrf():
                _reject_bad_csrf()
            question = request.form.get("question", "").strip()
            raw_edit_message_id = request.form.get("edit_message_id", "").strip()
            edit_message_id = None
            if raw_edit_message_id:
                try:
                    edit_message_id = int(raw_edit_message_id)
                except ValueError:
                    abort(400, "Invalid message id.")
                if edit_message_id < 1:
                    abort(400, "Invalid message id.")
            raw_conversation_id = request.form.get("conversation_id", "").strip()
            if raw_conversation_id:
                try:
                    conversation_id = int(raw_conversation_id)
                except ValueError:
                    abort(400, "Invalid conversation id.")
                if get_conversation_for_user(g.user["id"], conversation_id) is None:
                    abort(404)
            raw_document_ids = request.form.getlist("document_ids")
            if len(raw_document_ids) > 100:
                abort(400, "Select no more than 100 documents.")
            try:
                selected_document_ids = sorted(
                    {int(raw_id) for raw_id in raw_document_ids}
                )
            except ValueError:
                abort(400, "Invalid document selection.")
            if any(document_id < 1 for document_id in selected_document_ids):
                abort(400, "Invalid document selection.")
            ready_document_ids = {
                document["id"]
                for document in list_ready_documents_for_user(g.user["id"])
            }
            if not set(selected_document_ids).issubset(ready_document_ids):
                abort(404)
            if question:
                if len(question) > 10000:
                    abort(400, "Questions must be 10000 characters or fewer.")
                groq_settings = parse_groq_settings(request.form)
                if edit_message_id is not None and conversation_id is None:
                    abort(400, "Editing a question requires an existing conversation.")
                if conversation_id is None:
                    conversation_id = create_conversation(g.user["id"], question[:120])
                if conversation_id is None:
                    raise RuntimeError("Could not create a conversation for this answer.")
                if not update_conversation_document_selection(
                    g.user["id"], conversation_id, selected_document_ids
                ):
                    abort(404)
                prior_messages = (
                    list_messages_for_user(g.user["id"], conversation_id)
                )
                if edit_message_id is not None:
                    edit_position = next(
                        (
                            index
                            for index, message in enumerate(prior_messages)
                            if message["id"] == edit_message_id
                            and message["role"] == "user"
                        ),
                        None,
                    )
                    if edit_position is None:
                        abort(404)
                    prior_messages = prior_messages[:edit_position]
                session["groq_settings"] = groq_settings
                rag = get_rag(g.user["id"], **groq_settings)
                response = (
                    rag.ask(question, prior_messages, selected_document_ids)
                    if selected_document_ids
                    else rag.ask(question, prior_messages)
                )
                conversation = get_conversation_for_user(
                    g.user["id"], conversation_id
                )
                if conversation is None:
                    abort(404)
                if conversation["title"] == "New chat":
                    if not rename_conversation(
                        g.user["id"], conversation_id, question[:120]
                    ):
                        raise RuntimeError("Could not title this conversation.")
                reliability_data = asdict(response.reliability)
                reliability_data["retrieved_chunk_count"] = (
                    response.retrieved_chunk_count
                )
                if response.retrieval_trace is not None:
                    reliability_data["retrieval_trace"] = (
                        response.retrieval_trace
                    )
                if response.generation_metadata is not None:
                    reliability_data["generation_metadata"] = (
                        response.generation_metadata
                    )
                sources_json = json.dumps(
                    [asdict(source) for source in response.sources]
                )
                confidence_json = json.dumps(reliability_data)
                if edit_message_id is not None:
                    if replace_user_message_and_add_answer(
                        g.user["id"],
                        conversation_id,
                        edit_message_id,
                        question,
                        response.answer,
                        sources_json,
                        confidence_json,
                    ) is None:
                        abort(404)
                else:
                    if add_message(
                        g.user["id"], conversation_id, "user", question
                    ) is None:
                        raise RuntimeError("Could not save the question for this answer.")
                    if add_message(
                        g.user["id"],
                        conversation_id,
                        "assistant",
                        response.answer,
                        sources_json=sources_json,
                        confidence_json=confidence_json,
                    ) is None:
                        raise RuntimeError("Could not save the generated answer.")
        else:
            question_prefill = request.args.get("question", "").strip()
            if len(question_prefill) > 10000:
                abort(400, "Questions must be 10000 characters or fewer.")
            search_query = request.args.get("q", "").strip()
            if len(search_query) > 200:
                abort(400, "Conversation searches must be 200 characters or fewer.")
            if request.args.get("conversation_id"):
                try:
                    conversation_id = int(request.args["conversation_id"])
                except ValueError:
                    abort(400, "Invalid conversation id.")

        if request.method == "POST":
            search_query = ""
        return render_chat(conversation_id, question_prefill, search_query)

    @application.route("/chat/new", methods=["POST"])
    @login_required
    def new_chat():
        if not validate_csrf():
            _reject_bad_csrf()
        return redirect(url_for("home"))

    @application.route("/chat/<int:conversation_id>/rename", methods=["POST"])
    @login_required
    def rename_chat(conversation_id):
        if not validate_csrf():
            _reject_bad_csrf()
        title = request.form.get("title", "").strip()
        if not title or len(title) > 120:
            flash("Conversation titles must contain 1 to 120 characters.", "error")
        elif not rename_conversation(g.user["id"], conversation_id, title):
            abort(404)
        else:
            flash("Conversation renamed.", "success")
        return redirect(url_for("home", conversation_id=conversation_id))

    @application.route("/chat/<int:conversation_id>/delete", methods=["POST"])
    @login_required
    def delete_chat(conversation_id):
        if not validate_csrf():
            _reject_bad_csrf()
        if not delete_conversation(g.user["id"], conversation_id):
            abort(404)
        flash("Conversation deleted.", "success")
        return redirect(url_for("home"))

    @application.route("/chat/<int:conversation_id>/clear", methods=["POST"])
    @login_required
    def clear_chat(conversation_id):
        if not validate_csrf():
            _reject_bad_csrf()
        if not clear_conversation(g.user["id"], conversation_id):
            abort(404)
        flash("Conversation cleared.", "success")
        return redirect(url_for("home", conversation_id=conversation_id))

    @application.route(
        "/chat/<int:conversation_id>/regenerate/<int:message_id>",
        methods=["POST"],
    )
    @login_required
    def regenerate_answer(conversation_id, message_id):
        if not validate_csrf():
            _reject_bad_csrf()
        if get_conversation_for_user(g.user["id"], conversation_id) is None:
            abort(404)
        context = get_feedback_context_for_user(g.user["id"], message_id)
        if context is None or context["conversation_id"] != conversation_id:
            abort(404)
        previous_messages = list_messages_for_user(g.user["id"], conversation_id)
        answer_position = next(
            (
                index
                for index, message in enumerate(previous_messages)
                if message["id"] == message_id
            ),
            None,
        )
        if answer_position is None:
            abort(404)
        conversation = get_conversation_for_user(
            g.user["id"], conversation_id
        )
        selected_document_ids = json.loads(
            conversation["selected_document_ids_json"]
        )
        rag = get_rag(g.user["id"], **current_groq_settings())
        response = (
            rag.ask(
                context["question"],
                previous_messages[:answer_position][-8:],
                selected_document_ids,
            )
            if selected_document_ids
            else rag.ask(
                context["question"], previous_messages[:answer_position][-8:]
            )
        )
        if add_message(
            g.user["id"], conversation_id, "user", context["question"]
        ) is None:
            raise RuntimeError("Could not save the regenerated question.")
        reliability_data = asdict(response.reliability)
        reliability_data["retrieved_chunk_count"] = response.retrieved_chunk_count
        if response.retrieval_trace is not None:
            reliability_data["retrieval_trace"] = response.retrieval_trace
        if response.generation_metadata is not None:
            reliability_data["generation_metadata"] = (
                response.generation_metadata
            )
        if add_message(
            g.user["id"],
            conversation_id,
            "assistant",
            response.answer,
            sources_json=json.dumps([asdict(source) for source in response.sources]),
            confidence_json=json.dumps(reliability_data),
        ) is None:
            raise RuntimeError("Could not save the regenerated answer.")
        return redirect(url_for("home", conversation_id=conversation_id))

    @application.route("/feedback", methods=["POST"])
    @login_required
    def submit_feedback():
        if not validate_csrf():
            return jsonify(error="The form expired. Refresh the page and try again."), 400

        rating = request.form.get("rating", "").strip()
        if rating not in ("up", "down"):
            return jsonify(error="Choose thumbs up or thumbs down."), 400
        reason = request.form.get("reason", "").strip() or None

        try:
            message_id = int(request.form.get("message_id", ""))
        except (TypeError, ValueError):
            return jsonify(error="The answer reference is invalid."), 400
        if message_id < 1:
            return jsonify(error="The answer reference is invalid."), 400

        comment = request.form.get("comment", "").strip()
        if len(comment) > 2000:
            return jsonify(error="Feedback must be 2000 characters or fewer."), 400

        context = get_feedback_context_for_user(g.user["id"], message_id)
        if context is None:
            return jsonify(error="That answer was not found in your conversations."), 404
        if get_feedback_for_user_message(g.user["id"], message_id) is not None:
            return jsonify(error="You have already submitted feedback for that answer."), 409
        if rating == "down" and reason not in FEEDBACK_REASON_LABELS:
            return jsonify(error="Choose a category for negative feedback."), 400
        if rating == "up" and reason is not None:
            return jsonify(error="A negative-feedback category is not valid for a positive rating."), 400
        sources_json = context.get("sources_json") or "[]"
        try:
            parsed_sources = json.loads(sources_json)
        except json.JSONDecodeError as error:
            current_app.logger.exception(
                "Could not read citation data for feedback on message %s", message_id
            )
            return jsonify(error="The answer's citation data could not be saved."), 500
        if not isinstance(parsed_sources, list) or any(
            not isinstance(source, dict) for source in parsed_sources
        ):
            return jsonify(error="The answer's citation data is invalid."), 500
        sources_json = json.dumps(parsed_sources, ensure_ascii=False)

        feedback_id = add_feedback(
            g.user["id"],
            context["question"],
            context["answer"],
            rating,
            comment or None,
            conversation_id=context["conversation_id"],
            message_id=message_id,
            reason=reason,
            sources_json=sources_json,
        )
        if feedback_id is None:
            return jsonify(error="Feedback could not be linked to that answer."), 404
        return jsonify(message="Thank you. Your feedback has been saved.", id=feedback_id), 201

    @application.route("/register", methods=["GET", "POST"])
    def register():
        if g.user is not None:
            return redirect(url_for("dashboard"))
        error = None
        email = ""
        display_name = ""
        if request.method == "POST":
            if not validate_csrf():
                _reject_bad_csrf()
            email = request.form.get("email", "")
            display_name = request.form.get("display_name", "")
            user, error = register_user(
                email,
                request.form.get("password", ""),
                display_name,
                request.form.get("confirm_password", ""),
            )
            if user is not None:
                login_user(user["id"])
                return redirect(url_for("dashboard"))
        return render_template(
            "register.html",
            error=error,
            email=email,
            display_name=display_name,
        )

    @application.route("/login", methods=["GET", "POST"])
    def login():
        if g.user is not None:
            return redirect(url_for("dashboard"))
        error = None
        email = ""
        next_url = safe_next_url(request.values.get("next", ""))
        if request.method == "POST":
            if not validate_csrf():
                _reject_bad_csrf()
            email = request.form.get("email", "")
            next_url = safe_next_url(request.form.get("next", ""))
            user, error = authenticate(email, request.form.get("password", ""))
            if user is not None:
                login_user(user["id"])
                return redirect(next_url)
        return render_template("login.html", error=error, email=email, next_url=next_url)

    @application.route("/logout", methods=["POST"])
    def logout():
        if not validate_csrf():
            _reject_bad_csrf()
        logout_user()
        flash("You have been logged out.", "success")
        return redirect(url_for("login"))

    @application.route("/forgot-password", methods=["GET", "POST"])
    def forgot_password():
        error = None
        message = None
        reset_url = None
        email = ""
        if request.method == "POST":
            if not validate_csrf():
                _reject_bad_csrf()
            email = request.form.get("email", "")
            raw_token = request_password_reset(email)
            if config.SHOW_PASSWORD_RESET_LINK:
                message = "If an account exists for that email, a local reset link is available below. It expires after {} minutes.".format(
                    config.PASSWORD_RESET_MINUTES
                )
            else:
                message = "If an account exists for that email, reset instructions will be available after email delivery is configured."
            if raw_token and config.SHOW_PASSWORD_RESET_LINK:
                reset_url = url_for("reset_password", token=raw_token, _external=True)
        return render_template(
            "forgot_password.html",
            error=error,
            message=message,
            reset_url=reset_url,
            email=email,
            reset_minutes=config.PASSWORD_RESET_MINUTES,
        )

    @application.route("/reset-password/<token>", methods=["GET", "POST"], endpoint="reset_password")
    def reset_password_route(token):
        error = None
        if request.method == "POST":
            if not validate_csrf():
                _reject_bad_csrf()
            error = reset_password(
                token,
                request.form.get("password", ""),
                request.form.get("confirm_password", ""),
            )
            if error is None:
                logout_user()
                flash("Password updated. Log in with the new password.", "success")
                return redirect(url_for("login"))
        return render_template("reset_password.html", error=error)

    @application.route("/dashboard")
    @login_required
    def dashboard():
        counts = dashboard_counts(g.user["id"])
        documents = list_documents_for_user(g.user["id"])
        for document in documents:
            document["insights"] = (
                json.loads(document["insights_json"])
                if document["insights_json"]
                else None
            )
        return render_template("dashboard.html", counts=counts, documents=documents)

    @application.route("/research", methods=["GET", "POST"])
    @login_required
    def research_studio():
        user_documents = list_documents_for_user(g.user["id"])
        user_documents_by_id = {
            document["id"]: document for document in user_documents
        }
        available_documents = [
            document
            for document in user_documents
            if document["file_type"] == "pdf"
            and document["status"] == "ready"
        ]
        selected_document_ids = []
        mode = "summary"
        summary_type = "short"
        report = None
        report_id = None
        error_message = None
        response_status = 200

        if request.method == "POST":
            if not validate_csrf():
                _reject_bad_csrf()
            mode = request.form.get("mode", "summary")
            summary_type = request.form.get("summary_type", "short")
            raw_document_ids = request.form.getlist("document_ids")
            if not raw_document_ids or len(raw_document_ids) > MAX_STUDIO_DOCUMENTS:
                error_message = (
                    "Select between 1 and {} ready PDF documents.".format(
                        MAX_STUDIO_DOCUMENTS
                    )
                )
                response_status = 400
            else:
                try:
                    selected_document_ids = list(
                        dict.fromkeys(int(value) for value in raw_document_ids)
                    )
                except ValueError:
                    error_message = "The selected document list is invalid."
                    response_status = 400
                if not error_message and any(
                    document_id < 1 for document_id in selected_document_ids
                ):
                    error_message = "The selected document list is invalid."
                    response_status = 400

            selected_documents = []
            if not error_message:
                for document_id in selected_document_ids:
                    document = user_documents_by_id.get(document_id)
                    if document is None:
                        abort(404)
                    if (
                        document["file_type"] != "pdf"
                        or document["status"] != "ready"
                    ):
                        error_message = (
                            "Only your ready PDF documents can be analyzed."
                        )
                        response_status = 400
                        break
                    selected_documents.append(
                        {
                            "id": document["id"],
                            "original_name": document["original_name"],
                            "path": owned_document_path(g.user["id"], document),
                        }
                    )

            if not error_message:
                try:
                    report = generate_document_report(
                        selected_documents, mode, summary_type
                    )
                except DocumentStudioError as error:
                    current_app.logger.warning(
                        "Research Studio request rejected for user %s: %s",
                        g.user["id"],
                        error,
                    )
                    error_message = str(error)
                    response_status = 422
                except Exception:
                    current_app.logger.exception(
                        "Research Studio generation failed for user %s",
                        g.user["id"],
                    )
                    error_message = (
                        "The report could not be generated. Check the configured "
                        "Groq connection and try again."
                    )
                    response_status = 503
                if report is not None:
                    try:
                        report_id = add_research_report(
                            g.user["id"],
                            json.dumps(report, ensure_ascii=False),
                        )
                    except Exception:
                        current_app.logger.exception(
                            "Could not save Research Studio output for user %s",
                            g.user["id"],
                        )
                        error_message = (
                            "The report was generated, but could not be saved "
                            "for download."
                        )
                        response_status = 500

        return (
            render_template(
                "research_studio.html",
                documents=available_documents,
                selected_document_ids=selected_document_ids,
                mode=mode,
                summary_type=summary_type,
                summary_types=(
                    ("short", "Short summary"),
                    ("detailed", "Detailed summary"),
                    ("chapter-wise", "Chapter-wise summary"),
                    ("key-points", "Key points"),
                    ("definitions", "Important definitions"),
                    ("findings", "Findings and methodology"),
                ),
                report=report,
                report_id=report_id,
                error_message=error_message,
                max_documents=MAX_STUDIO_DOCUMENTS,
            ),
            response_status,
        )

    @application.route("/research/reports/<int:report_id>/export.md")
    @login_required
    def export_research_report(report_id):
        stored_report = get_research_report_for_user(g.user["id"], report_id)
        if stored_report is None:
            abort(404)
        try:
            report = json.loads(stored_report["report_json"])
        except json.JSONDecodeError:
            current_app.logger.exception(
                "Stored Research Studio report %s is invalid", report_id
            )
            abort(500)
        if not isinstance(report, dict):
            current_app.logger.error(
                "Stored Research Studio report %s is not a JSON object", report_id
            )
            abort(500)
        markdown = research_report_markdown(report)
        filename = re.sub(r"[^A-Za-z0-9._-]+", "-", report["title"]).strip("-._")
        filename = (filename or "research-report")[:80]
        return Response(
            markdown,
            mimetype="text/markdown",
            headers={
                "Content-Disposition": 'attachment; filename="{}.md"'.format(
                    filename
                )
            },
        )

    @application.route("/study", methods=["GET", "POST"])
    @login_required
    def study_mode():
        all_documents = list_documents_for_user(g.user["id"])
        documents_by_id = {document["id"]: document for document in all_documents}
        available_documents = [
            document
            for document in all_documents
            if document["file_type"] == "pdf" and document["status"] == "ready"
        ]
        selected_document_ids = []
        mode = "quiz"
        difficulty = "medium"
        item_count = 10
        error_message = None
        response_status = 200

        if request.method == "POST":
            if not validate_csrf():
                _reject_bad_csrf()
            mode = request.form.get("mode", "quiz")
            difficulty = request.form.get("difficulty", "medium")
            try:
                item_count = int(request.form.get("item_count", "10"))
            except ValueError:
                item_count = 0
                error_message = "Choose a valid number of study items."
                response_status = 400
            raw_document_ids = request.form.getlist("document_ids")
            if not error_message and (
                not raw_document_ids
                or len(raw_document_ids) > MAX_STUDIO_DOCUMENTS
            ):
                error_message = (
                    "Select between 1 and {} ready PDF documents.".format(
                        MAX_STUDIO_DOCUMENTS
                    )
                )
                response_status = 400
            if not error_message:
                try:
                    selected_document_ids = list(
                        dict.fromkeys(int(value) for value in raw_document_ids)
                    )
                except ValueError:
                    error_message = "The selected document list is invalid."
                    response_status = 400
                if not error_message and any(
                    document_id < 1 for document_id in selected_document_ids
                ):
                    error_message = "The selected document list is invalid."
                    response_status = 400

            selected_documents = []
            if not error_message:
                for document_id in selected_document_ids:
                    document = documents_by_id.get(document_id)
                    if document is None:
                        abort(404)
                    if (
                        document["file_type"] != "pdf"
                        or document["status"] != "ready"
                    ):
                        error_message = (
                            "Only your ready PDF documents can be used in Study Mode."
                        )
                        response_status = 400
                        break
                    selected_documents.append(
                        {
                            "id": document["id"],
                            "original_name": document["original_name"],
                            "path": owned_document_path(g.user["id"], document),
                        }
                    )

            if not error_message:
                try:
                    material = generate_study_material(
                        selected_documents,
                        mode,
                        difficulty,
                        item_count,
                    )
                except DocumentStudioError as error:
                    current_app.logger.warning(
                        "Study Mode request rejected for user %s: %s",
                        g.user["id"],
                        error,
                    )
                    error_message = str(error)
                    response_status = 422
                except Exception:
                    current_app.logger.exception(
                        "Study Mode generation failed for user %s", g.user["id"]
                    )
                    error_message = (
                        "Study material could not be generated. Check the "
                        "configured Groq connection and try again."
                    )
                    response_status = 503
                if error_message is None:
                    try:
                        study_set_id = add_study_set(
                            g.user["id"],
                            material["title"],
                            mode,
                            difficulty,
                            json.dumps(selected_document_ids),
                            json.dumps(material, ensure_ascii=False),
                        )
                    except Exception:
                        current_app.logger.exception(
                            "Could not save Study Mode material for user %s",
                            g.user["id"],
                        )
                        error_message = (
                            "Study material was generated, but could not be saved."
                        )
                        response_status = 500
                    else:
                        return redirect(
                            url_for("study_mode", set_id=study_set_id)
                        )

        active_set = None
        attempt = None
        attempts = []
        raw_set_id = request.args.get("set_id", "").strip()
        raw_attempt_id = request.args.get("attempt_id", "").strip()
        if raw_attempt_id and not raw_set_id:
            abort(400, "A study set is required to view a quiz attempt.")
        if raw_set_id:
            try:
                set_id = int(raw_set_id)
            except ValueError:
                abort(400, "The study set reference is invalid.")
            if set_id < 1:
                abort(400, "The study set reference is invalid.")
            stored_set = get_study_set_for_user(g.user["id"], set_id)
            if stored_set is None:
                abort(404)
            try:
                active_set = dict(stored_set)
                active_set["document_ids"] = json.loads(
                    active_set["document_ids_json"]
                )
                active_set["material"] = json.loads(active_set["material_json"])
            except json.JSONDecodeError:
                current_app.logger.exception(
                    "Stored Study Mode set %s is invalid", set_id
                )
                abort(500)
            if (
                not isinstance(active_set["document_ids"], list)
                or not isinstance(active_set["material"], dict)
                or not isinstance(active_set["material"].get("items"), list)
                or not (
                    1
                    <= len(active_set["material"]["items"])
                    <= MAX_STUDY_ITEMS
                )
                or active_set["material"].get("mode") != active_set["mode"]
            ):
                current_app.logger.error("Stored Study Mode set %s has invalid data", set_id)
                abort(500)
            selected_document_ids = active_set["document_ids"]
            mode = active_set["mode"]
            difficulty = active_set["difficulty"]
            item_count = len(active_set["material"].get("items", []))
            attempts = list_study_attempts_for_user(g.user["id"], set_id)
            if raw_attempt_id:
                try:
                    attempt_id = int(raw_attempt_id)
                except ValueError:
                    abort(400, "The quiz attempt reference is invalid.")
                attempt = get_study_attempt_for_user(
                    g.user["id"], set_id, attempt_id
                )
                if attempt is None:
                    abort(404)
                try:
                    attempt["answers"] = json.loads(attempt["answers_json"])
                except json.JSONDecodeError:
                    current_app.logger.exception(
                        "Stored Study Mode attempt %s is invalid", attempt_id
                    )
                    abort(500)
                if not isinstance(attempt["answers"], list):
                    abort(500)
                if len(attempt["answers"]) != item_count:
                    current_app.logger.error(
                        "Stored Study Mode attempt %s does not match its set",
                        attempt_id,
                    )
                    abort(500)

        return (
            render_template(
                "study_mode.html",
                documents=available_documents,
                selected_document_ids=selected_document_ids,
                mode=mode,
                difficulty=difficulty,
                item_count=item_count,
                mode_labels=STUDY_MODE_LABELS,
                difficulty_options=STUDY_DIFFICULTIES,
                max_items=MAX_STUDY_ITEMS,
                max_documents=MAX_STUDIO_DOCUMENTS,
                study_sets=list_study_sets_for_user(g.user["id"]),
                active_set=active_set,
                attempt=attempt,
                attempts=attempts,
                error_message=error_message,
            ),
            response_status,
        )

    @application.route(
        "/study/<int:study_set_id>/attempts", methods=["POST"]
    )
    @login_required
    def submit_study_attempt(study_set_id):
        if not validate_csrf():
            _reject_bad_csrf()
        stored_set = get_study_set_for_user(g.user["id"], study_set_id)
        if stored_set is None:
            abort(404)
        if stored_set["mode"] != "quiz":
            abort(400, "Only multiple-choice quizzes can be scored.")
        try:
            material = json.loads(stored_set["material_json"])
        except json.JSONDecodeError:
            current_app.logger.exception(
                "Stored Study Mode set %s is invalid", study_set_id
            )
            abort(500)
        items = material.get("items") if isinstance(material, dict) else None
        if not isinstance(items, list) or not 1 <= len(items) <= MAX_STUDY_ITEMS:
            abort(500)

        answers = []
        correct_answers = 0
        for index, item in enumerate(items):
            raw_answer = request.form.get("answer_{}".format(index), "").strip()
            options = item.get("options") if isinstance(item, dict) else None
            correct_index = (
                item.get("correct_index") if isinstance(item, dict) else None
            )
            if (
                not isinstance(options, list)
                or isinstance(correct_index, bool)
                or not isinstance(correct_index, int)
                or not 0 <= correct_index < len(options)
            ):
                current_app.logger.error(
                    "Stored quiz set %s contains an invalid question", study_set_id
                )
                abort(500)
            if not raw_answer:
                answers.append(None)
                continue
            try:
                answer = int(raw_answer)
            except ValueError:
                abort(400, "A submitted quiz answer is invalid.")
            if not 0 <= answer < len(options):
                abort(400, "A submitted quiz answer is invalid.")
            answers.append(answer)
            if answer == correct_index:
                correct_answers += 1
        if not any(answer is not None for answer in answers):
            abort(400, "Answer at least one question before submitting.")
        attempt_id = add_study_attempt(
            g.user["id"],
            study_set_id,
            json.dumps(answers),
            correct_answers,
            len(items),
        )
        if attempt_id is None:
            abort(404)
        return redirect(
            url_for(
                "study_mode",
                set_id=study_set_id,
                attempt_id=attempt_id,
            )
        )

    @application.route("/documents/<int:document_id>/preview")
    @login_required
    def preview_document(document_id):
        document = get_document_for_user(g.user["id"], document_id)
        if document is None or document["file_type"] != "pdf":
            abort(404)
        stored_path = owned_document_path(g.user["id"], document)
        if not stored_path.is_file():
            abort(404)
        return send_file(
            stored_path,
            mimetype="application/pdf",
            as_attachment=False,
            download_name=document["original_name"],
            conditional=True,
        )

    @application.route("/documents/<int:document_id>/search")
    @login_required
    def search_pdf(document_id):
        document = get_document_for_user(g.user["id"], document_id)
        if document is None or document["file_type"] != "pdf":
            abort(404)
        stored_path = owned_document_path(g.user["id"], document)
        if not stored_path.is_file():
            abort(404)

        query = request.args.get("q", "").strip()
        if len(query) > 200:
            return jsonify(error="PDF searches must be 200 characters or fewer."), 400

        results = []
        truncated = False
        try:
            with stored_path.open("rb") as pdf_file:
                reader = PdfReader(pdf_file)
                if reader.is_encrypted:
                    return jsonify(error="Password-protected PDFs cannot be searched."), 422
                page_count = len(reader.pages)
                if query:
                    pattern = re.compile(re.escape(query), re.IGNORECASE)
                    for page_index, page in enumerate(reader.pages, start=1):
                        text = page.extract_text() or ""
                        match = pattern.search(text)
                        if match is None:
                            continue
                        if len(results) == 50:
                            truncated = True
                            break
                        start = max(0, match.start() - 80)
                        end = min(len(text), match.end() + 120)
                        results.append(
                            {
                                "page_number": page_index,
                                "snippet": " ".join(text[start:end].split()),
                            }
                        )
        except Exception:
            current_app.logger.exception(
                "PDF text search failed for user %s, document %s",
                g.user["id"],
                document_id,
            )
            return jsonify(error="Could not search the PDF text."), 422

        return jsonify(
            page_count=page_count,
            results=results,
            truncated=truncated,
        )

    @application.route("/documents/<int:document_id>/analyze", methods=["POST"])
    @login_required
    def analyze_document(document_id):
        if not validate_csrf():
            _reject_bad_csrf()
        document = get_document_for_user(g.user["id"], document_id)
        if document is None:
            abort(404)
        if document["file_type"] != "pdf":
            abort(404)
        if document["status"] != "ready":
            return _upload_result_response(
                [
                    {
                        "name": document["original_name"],
                        "status": "failed",
                        "error": "Only indexed PDFs can be analyzed.",
                        "http_status": 409,
                    }
                ]
            )
        analysis = analyze_owned_pdf(g.user["id"], document)
        if analysis["analysis_status"] == "ready":
            result = {
                "name": document["original_name"],
                "status": "ready",
                "message": "AI insights generated.",
                "http_status": 200,
            }
        else:
            result = {
                "name": document["original_name"],
                "status": "failed",
                "error": analysis["analysis_error"],
                "http_status": 503,
            }
        return _upload_result_response([result])

    @application.route("/documents/upload", methods=["POST"])
    @login_required
    def upload_documents():
        if not validate_csrf():
            _reject_bad_csrf()

        uploads = [
            upload
            for upload in request.files.getlist("files")
            if upload.filename and upload.filename.strip()
        ]
        if not uploads:
            response = {"error": "Choose at least one document to upload."}
            if request.accept_mimetypes.best == "application/json":
                return jsonify(response), 400
            flash(response["error"], "error")
            return redirect(url_for("dashboard"))

        results = []
        for upload in uploads:
            saved = None
            try:
                saved = save_uploaded_file(upload, g.user["id"])
            except UploadValidationError as error:
                results.append(
                    {
                        "name": upload.filename,
                        "status": "failed",
                        "error": str(error),
                        "http_status": error.status_code,
                    }
                )
                continue

            document_id = create_document_record(
                g.user["id"],
                saved["original_name"],
                saved["stored_name"],
                saved["file_type"],
                saved["size_bytes"],
                saved["content_hash"],
            )
            if document_id is None:
                existing = get_document_by_hash(g.user["id"], saved["content_hash"])
                saved["path"].unlink()
                if existing is not None and existing["status"] == "failed":
                    results.append(index_owned_document(g.user["id"], existing))
                    continue
                results.append(
                    {
                        "name": saved["original_name"],
                        "status": "duplicate",
                        "error": "This document has already been uploaded.",
                        "http_status": 409,
                    }
                )
                continue

            add_processing_record(g.user["id"], document_id, "upload", "complete")
            document = get_document_for_user(g.user["id"], document_id)
            results.append(index_owned_document(g.user["id"], document))

        if request.accept_mimetypes.best == "application/json":
            status_codes = [item["http_status"] for item in results]
            status_code = (
                status_codes[0]
                if len(status_codes) == 1
                else (201 if all(code == 201 for code in status_codes) else 207)
            )
            return jsonify(results=results), status_code

        for result in results:
            category = "success" if result["status"] == "ready" else "error"
            message = result.get("error", result["status"])
            if result.get("analysis_error"):
                message += " AI insights: " + result["analysis_error"]
            flash(
                "{}: {}".format(result["name"], message),
                category,
            )
        return redirect(url_for("dashboard"))

    @application.route("/documents/<int:document_id>/delete", methods=["POST"])
    @login_required
    def delete_document(document_id):
        if not validate_csrf():
            _reject_bad_csrf()
        document = get_document_for_user(g.user["id"], document_id)
        if document is None:
            abort(404)

        stored_path = owned_document_path(g.user["id"], document)

        try:
            vectorstore = get_user_vectorstore(g.user["id"])
            vectorstore.delete(filter={"document_id": document_id})
            if stored_path.exists():
                stored_path.unlink()
            delete_document_record(g.user["id"], document_id)
        except Exception:
            current_app.logger.exception(
                "Document deletion failed for user %s, document %s",
                g.user["id"],
                document_id,
            )
            flash("Could not delete the document. Please try again.", "error")
            return redirect(url_for("dashboard"))

        flash("Document deleted.", "success")
        return redirect(url_for("dashboard"))

    def _upload_result_response(results):
        if request.accept_mimetypes.best == "application/json":
            status_codes = [item["http_status"] for item in results]
            status_code = (
                status_codes[0]
                if len(status_codes) == 1
                else (201 if all(code == 201 for code in status_codes) else 207)
            )
            return jsonify(results=results), status_code
        for result in results:
            category = "success" if result["status"] == "ready" else "error"
            message = result.get("error") or result.get("message") or result["status"]
            if result.get("analysis_error"):
                message += " AI insights: " + result["analysis_error"]
            flash(
                "{}: {}".format(result["name"], message),
                category,
            )
        return redirect(url_for("dashboard"))

    @application.route("/documents/<int:document_id>/retry", methods=["POST"])
    @login_required
    def retry_document(document_id):
        if not validate_csrf():
            _reject_bad_csrf()
        document = get_document_for_user(g.user["id"], document_id)
        if document is None:
            abort(404)
        if document["status"] != "failed":
            result = {
                "name": document["original_name"],
                "status": "duplicate",
                "error": "Only a failed document can be retried. Re-upload to replace it.",
                "http_status": 409,
            }
            return _upload_result_response([result])
        return _upload_result_response([index_owned_document(g.user["id"], document)])

    @application.route("/documents/<int:document_id>/reprocess", methods=["POST"])
    @login_required
    def reprocess_document(document_id):
        if not validate_csrf():
            _reject_bad_csrf()
        document = get_document_for_user(g.user["id"], document_id)
        if document is None:
            abort(404)
        if document["status"] not in ("ready", "failed"):
            return _upload_result_response(
                [
                    {
                        "name": document["original_name"],
                        "status": "failed",
                        "error": "Only ready or failed documents can be reprocessed.",
                        "http_status": 409,
                    }
                ]
            )

        try:
            get_user_vectorstore(g.user["id"]).delete(
                filter={"document_id": document_id}
            )
        except Exception:
            current_app.logger.exception(
                "Failed to remove old vectors before reprocessing document %s",
                document_id,
            )
            return _upload_result_response(
                [
                    {
                        "name": document["original_name"],
                        "status": "failed",
                        "error": "The existing index could not be cleared. Try again.",
                        "http_status": 422,
                    }
                ]
            )

        return _upload_result_response(
            [index_owned_document(g.user["id"], document)]
        )

    @application.route("/documents/<int:document_id>/replace", methods=["POST"])
    @login_required
    def replace_document(document_id):
        if not validate_csrf():
            _reject_bad_csrf()
        document = get_document_for_user(g.user["id"], document_id)
        if document is None:
            abort(404)

        uploads = [
            upload
            for upload in request.files.getlist("files")
            if upload.filename and upload.filename.strip()
        ]
        if len(uploads) != 1:
            return _upload_result_response(
                [
                    {
                        "name": document["original_name"],
                        "status": "failed",
                        "error": "Choose one replacement file.",
                        "http_status": 400,
                    }
                ]
            )

        try:
            saved = save_uploaded_file(uploads[0], g.user["id"])
        except UploadValidationError as error:
            return _upload_result_response(
                [
                    {
                        "name": uploads[0].filename,
                        "status": "failed",
                        "error": str(error),
                        "http_status": error.status_code,
                    }
                ]
            )

        existing = get_document_by_hash(g.user["id"], saved["content_hash"])
        if existing is not None and existing["id"] != document_id:
            saved["path"].unlink()
            return _upload_result_response(
                [
                    {
                        "name": saved["original_name"],
                        "status": "duplicate",
                        "error": "This document has already been uploaded.",
                        "http_status": 409,
                    }
                ]
            )
        if existing is not None and existing["status"] == "ready":
            saved["path"].unlink()
            return _upload_result_response(
                [
                    {
                        "name": saved["original_name"],
                        "status": "duplicate",
                        "error": "This document has already been uploaded.",
                        "http_status": 409,
                    }
                ]
            )
        if existing is not None:
            saved["path"].unlink()
            return _upload_result_response(
                [index_owned_document(g.user["id"], existing)]
            )

        try:
            get_user_vectorstore(g.user["id"]).delete(
                filter={"document_id": document_id}
            )
        except Exception:
            current_app.logger.exception(
                "Failed to remove old vectors before replacing document %s",
                document_id,
            )
            saved["path"].unlink()
            return _upload_result_response(
                [
                    {
                        "name": saved["original_name"],
                        "status": "failed",
                        "error": "The previous index could not be replaced. Try again.",
                        "http_status": 422,
                    }
                ]
            )

        folder = ensure_user_storage(g.user["id"]).resolve()
        old_path = (folder / document["stored_name"]).resolve()
        if old_path.is_relative_to(folder) and old_path.exists():
            old_path.unlink()
        replace_document_file(
            g.user["id"],
            document_id,
            saved["original_name"],
            saved["stored_name"],
            saved["file_type"],
            saved["size_bytes"],
            saved["content_hash"],
        )
        updated = get_document_for_user(g.user["id"], document_id)
        return _upload_result_response([index_owned_document(g.user["id"], updated)])

    def admin_feedback_filters():
        rating = request.args.get("rating", "").strip()
        reason = request.args.get("reason", "").strip()
        resolved = request.args.get("resolved", "").strip()
        search = request.args.get("q", "").strip()
        start_date = request.args.get("from", "").strip()
        end_date = request.args.get("to", "").strip()
        if rating and rating not in ("up", "down"):
            abort(400, "Invalid feedback rating filter.")
        if reason and reason not in FEEDBACK_REASON_LABELS:
            abort(400, "Invalid feedback category filter.")
        if resolved and resolved not in ("0", "1"):
            abort(400, "Invalid feedback resolution filter.")
        if len(search) > 200:
            abort(400, "Feedback searches must be 200 characters or fewer.")
        for value in (start_date, end_date):
            if value:
                try:
                    parsed_date = date.fromisoformat(value)
                except ValueError:
                    abort(400, "Feedback dates must use YYYY-MM-DD format.")
                if parsed_date.isoformat() != value:
                    abort(400, "Feedback dates must use YYYY-MM-DD format.")
        if start_date and end_date and start_date > end_date:
            abort(400, "The start date must be on or before the end date.")
        filters = {
            "rating": rating,
            "reason": reason,
            "resolved": resolved,
            "start_date": start_date,
            "end_date": end_date,
            "search": search,
        }
        query = {
            "rating": rating,
            "reason": reason,
            "resolved": resolved,
            "from": start_date,
            "to": end_date,
            "q": search,
        }
        return filters, query

    @application.route("/admin")
    @admin_required
    def admin():
        return render_template("admin.html", counts=admin_counts())

    @application.route("/admin/feedback")
    @admin_required
    def admin_feedback():
        filters, query = admin_feedback_filters()
        try:
            page = int(request.args.get("page", "1"))
        except ValueError:
            abort(400, "Feedback page must be a positive number.")
        if page < 1:
            abort(400, "Feedback page must be a positive number.")
        page_size = 25
        result = admin_feedback_records(filters, limit=page_size, offset=(page - 1) * page_size)
        page_count = max(1, (result["total"] + page_size - 1) // page_size)
        if page > page_count:
            page = page_count
            result = admin_feedback_records(
                filters, limit=page_size, offset=(page - 1) * page_size
            )
        for record in result["records"]:
            try:
                sources = json.loads(record["sources_json"] or "[]")
            except json.JSONDecodeError:
                current_app.logger.exception(
                    "Malformed citation snapshot on feedback record %s",
                    record["id"],
                )
                sources = None
            record["sources"] = (
                sources
                if isinstance(sources, list)
                and all(isinstance(source, dict) for source in sources)
                else None
            )
            record["reason_label"] = FEEDBACK_REASON_LABELS.get(
                record["reason"], "Not specified"
            )
        return render_template(
            "admin_feedback.html",
            records=result["records"],
            total=result["total"],
            counts=admin_counts(),
            page=page,
            page_count=page_count,
            page_size=page_size,
            filters=filters,
            filter_query=query,
            reason_labels=FEEDBACK_REASON_LABELS,
            analytics=admin_feedback_analytics(),
        )

    @application.route("/admin/feedback/<int:feedback_id>/resolve", methods=["POST"])
    @admin_required
    def resolve_admin_feedback(feedback_id):
        if not validate_csrf():
            _reject_bad_csrf()
        resolved = request.form.get("resolved") == "1"
        if not set_feedback_resolved(feedback_id, g.user["id"], resolved):
            abort(404)
        flash(
            "Feedback marked as resolved." if resolved else "Feedback reopened.",
            "success",
        )
        return redirect(request.referrer or url_for("admin_feedback"))

    @application.route("/admin/feedback/export.csv")
    @admin_required
    def admin_feedback_export():
        filters, _ = admin_feedback_filters()
        result = admin_feedback_records(filters, limit=None)
        output = io.StringIO(newline="")
        writer = csv.writer(output, lineterminator="\r\n")
        writer.writerow(
            (
                "feedback_id",
                "user_id",
                "user_email",
                "conversation_id",
                "message_id",
                "rating",
                "reason",
                "comment",
                "question",
                "answer",
                "sources_json",
                "resolved",
                "resolved_at",
                "created_at",
            )
        )
        for record in result["records"]:
            values = (
                record["id"],
                record["user_id"],
                record["user_email"],
                record["conversation_id"],
                record["message_id"],
                record["rating"],
                record["reason"],
                record["comment"],
                record["question"],
                record["answer"],
                record["sources_json"],
                "resolved" if record["resolved"] else "unresolved",
                record["resolved_at"],
                record["created_at"],
            )
            writer.writerow(
                tuple(_spreadsheet_safe(value) for value in values)
            )
        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={
                "Content-Disposition": 'attachment; filename="docuquery-feedback.csv"'
            },
        )

    return application


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
