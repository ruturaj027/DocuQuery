# DocuQuery – AI-Powered Document Question Answering System

This project answers questions from documents indexed in Pinecone. It does not use general knowledge as a fallback when a question cannot be answered from the retrieved document excerpts.

## Local Setup (Windows PowerShell)

Run these commands from the project directory:

1. Create a virtual environment:

   ```powershell
   py -m venv .venv
   ```

2. Activate the environment:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Create your environment file:

   ```powershell
   Copy-Item .env.example .env
   ```

   Edit `.env` with your own credentials.

5. Run tests:

   ```powershell
   python -m unittest discover -s tests -v
   ```

6. Start the application:

   ```powershell
   python app.py
   ```

7. Open your browser:

   `http://127.0.0.1:5000`

The local Flask server is for development only. Never commit `.env`; it is ignored by `.gitignore`. Keep API keys, administrator credentials, and the production `SECRET_KEY` in environment variables or a hosting secret manager.

## PDF Workflow

1. Put shared PDF files in `data/raw/`.
2. Set `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`, and `GROQ_API_KEY` in `.env`.
3. Run `python ingest.py` to load, split, embed, and index the PDFs.
4. Run `python query.py` for the terminal interface or `python app.py` for the web interface.

## Web Document Library

Signed-in users can upload PDF, DOCX, TXT, and CSV files from the dashboard.

Multiple files can be selected or dragged into the upload area; the browser uploads up to three files concurrently and shows aggregate transfer progress. Each file is limited to 50 MB.

PDFs are checked for a PDF signature and readable, unencrypted pages before they are accepted.

Uploaded files are stored under `data/users/<id>` with generated storage names, while the SQLite record retains the display name, size, upload date, processing status, and indexed chunk count.

The SHA-256 content hash prevents processing the same ready file twice for one user. Uploading those same bytes again after a failed attempt retries indexing.

Ready documents can be reprocessed; re-upload on a library card replaces that document with a different file.

PDF previews are served inline only after the signed-in user is confirmed to own the document.

The `documents.indexed_chunks` column and the conversation's selected-document scope are added by idempotent startup migrations, so existing SQLite databases keep their records and default to all documents for earlier conversations.

User-uploaded vectors are indexed in a Pinecone namespace derived from the authenticated user id; web questions search only that user's namespace.

The original shared Pinecone index remains available to the local `query.py` tool, but is not used as a fallback in the authenticated web application.

## PDF Document Intelligence

After a PDF is indexed, the web app uses the configured Groq model to generate:

- Summary
- Main topic
- Key topics
- Keywords
- Document-specific suggested questions
- Recommended next actions

Page count comes from the PDF itself; the title uses PDF metadata when present and otherwise the uploaded filename.

The model receives extracted PDF text and metadata only, not a generic question template.

For large documents, analysis uses representative excerpts sampled across up to 32 pages and bounded to 24,000 characters; the dashboard labels this sampled scope.

Scanned PDFs without selectable text are not OCR-processed.

Insights and their status are stored with the user's document record. If the Groq request or response validation fails, indexing remains successful and the dashboard reports a separate analysis error with an option to retry analysis without re-indexing the document.

Suggested questions and actions prefill the existing chat composer and use the conversation's selected document scope.

## Research Studio

The authenticated `/research` page uses only ready PDFs owned by the signed-in user.

It can generate:

- Short summaries
- Detailed summaries
- Chapter-wise summaries
- Key-point summaries
- Definition summaries
- Findings summaries
- Comparisons of two or more PDFs
- Structured research reports with themes, findings, gaps, and a literature review draft

Comparison reports include a per-document table, common topics, differences, methodology, advantages, disadvantages, findings, and conflicting information.

Research Studio sends extracted page text to the configured Groq model.

To keep requests bounded, each request accepts up to eight PDFs and samples at most 32 pages and 24,000 characters across the selected files.

Scanned PDFs without selectable text are not OCR-processed.

The page labels and source snippets come from the actual PDFs.

Generated source references are checked against the supplied page excerpts and mapped server-side to the owning document and actual page before links are rendered.

Invalid model references or incomplete output are reported as errors rather than replaced with sample content.

Reports are saved to the account's SQLite records and can be downloaded as Markdown. Report exports and stored reports are scoped to their owner.

These are source-referenced AI drafts, not independently verified conclusions. Reference validation proves that a cited excerpt was supplied to the model; it does not prove that the excerpt semantically entails every generated statement. Review the linked page and excerpt before relying on a finding.

## Study Mode

The authenticated `/study` page creates the following learning materials from the selected user's ready PDFs:

- Multiple-choice quizzes
- Flashcards
- Question-and-answer sets
- Interview questions
- Contextual definitions
- Chapter and section summaries

Users choose difficulty and between 1 and 20 items.

The same bounded PDF extraction and page-level citations as Research Studio are used; each generated item must cite real supplied source references or generation is rejected.

Generated study sets and quiz attempts are saved per user.

Quiz scores compare the selected answers with the answer key returned by the model; they are not an independent verification of factual correctness.

The result view reveals the saved answer and explanation with its cited PDF page.

Study sets, attempts, and research reports are stored in SQLite and cascade with their owning account.

## Hybrid Retrieval and Document-Grounded Answers

Web answers use hybrid retrieval:

- Pinecone semantic search
- A local BM25 keyword index built from the same user-owned chunks
- Reciprocal Rank Fusion (RRF) to combine the two ranked lists

RRF scores combine ranks and are not vector similarities or answer-confidence values.

BM25 indexes are cached per user and rebuilt when the ready-document set changes. Both retrieval paths apply the same selected-document scope.

Web answers include citations built from the actual retrieved chunks, including:

- Source name
- Page when available
- Excerpt
- Chunk reference
- Pinecone retrieval score when available

The chat's Retrieval debugging panel shows the original question, context-augmented query, candidate counts, final reranked chunks, their semantic/BM25/RRF scores, and the exact context sent to the LLM.

The final context is saved with the authenticated conversation for inspection.

If there are no retrieved chunks, the web RAG returns:

`I couldn't find sufficient information in your uploaded documents.`

## PDF Source Citations and Preview

PDF source citations from owned uploaded PDFs open in a split-screen preview using the browser's built-in PDF viewer.

Page navigation and zoom use the PDF viewer URL fragment; previous/next controls are bounded by the actual PDF page count.

The authenticated PDF search endpoint searches extracted page text and returns matching page numbers and excerpts.

It does not alter the PDF or claim to highlight a passage; visible text highlighting is not supported by this embedded browser viewer.

Citations for non-PDF files or sources without a matching owned document remain visible without a PDF preview action.

## Answer Reliability

Answer reliability is an explicitly estimated 0–100 heuristic.

It combines:

- Query/evidence term overlap (35%)
- Cited-source coverage (20%)
- Answer/cited-evidence term overlap (25%)
- Numeric evidence consistency (20%)

The consistency check verifies that answer numbers and percentages occur in the cited excerpts; it does not detect general semantic contradictions.

The interface also reports the number of cited supporting chunks and documents.

Reliability labels:

| Score | Label |
|---|---|
| 75–100 | High |
| 45–74 | Medium |
| 0–44 | Low |

Vector similarity is not treated as answer confidence.

Before displaying a generated answer, the RAG pipeline requires at least one valid retrieved citation on every sentence, non-zero lexical query and answer grounding, a reliability score of at least 45, and support for every answer number in its cited excerpts.

Otherwise it returns the exact insufficient-information response and hides the retrieved-source cards for that answer.

This is a conservative, explainable guard, not semantic entailment: it can reject correct paraphrases, and it cannot guarantee that every non-numeric statement is true.

The score is not a calibrated probability of correctness.

## Accounts

The web app requires a login. `query.py` is still a local developer tool and does not check accounts.

The database file is `data/docuquery.db`.

A normal account cannot open `/admin`.

Register at:

`http://127.0.0.1:5000/register`

After signing in, use the dashboard to upload, search, and delete your documents.

Answers include source document names and page numbers when the loader provides page metadata.

If retrieval finds no relevant content, the system avoids using general knowledge as a fallback.

## Answer Feedback

After an answer is generated, the signed-in user can submit thumbs up/down and an optional comment.

Negative ratings require one category:

- Incorrect answer
- Irrelevant answer
- Missing information
- Incorrect source
- Poor explanation
- Other

Feedback is linked to the user's stored question, answer, conversation, assistant message, and a snapshot of the answer's citations.

The server verifies ownership rather than trusting question, answer, or citation text from the browser.

Existing databases receive additive feedback columns during startup.

Feedback is for quality analysis and does not automatically train or modify the model.

## Chat Interface

The chat page provides:

- User-specific conversation list
- New, rename, delete, and clear actions
- Title-and-message search
- Timestamps
- Copy and regenerate controls
- Document-grounded suggested questions
- Responsive light/dark theme

The composer exposes only the server-configured Groq model allowlist, temperature (0–2), maximum output tokens, and an opt-in Groq streaming request.

Model settings remain in the signed user session; the model, settings, response time, and provider token usage (when reported) are saved with each answer.

Suggested questions reuse the insights generated from the user's PDFs and are limited to the conversation's selected document scope.

Each conversation can use all of the user's ready documents or an explicitly selected subset.

The selection is persisted with the conversation and applied as a Pinecone `document_id` metadata filter; selected ids are checked against the signed-in user's ready documents before querying.

Users can edit a prior question. DocuQuery generates the revised answer using only earlier turns as context, then replaces that question and removes later turns after generation succeeds.

Follow-up prompts include up to eight prior messages (with each message bounded to 1200 characters) to resolve references; the prior conversation is context only, never factual evidence.

Answers still must be supported and cited by retrieved excerpts.

Markdown is rendered as safe text, headings, lists, tables, and code blocks; generated HTML is not inserted into the page.

Groq streaming is opt-in. The server buffers streamed chunks until citation and reliability checks finish, so unvalidated text is never shown; the interface does not display tokens incrementally and cannot stop an in-flight request.

If `GROQ_API_KEY` is missing, the chat send control is disabled.

The installed `langchain-groq` streaming adapter does not provide token-usage metadata, so usage and output speed are shown only when the provider returns those values.

## Admin Dashboard

The role-protected `/admin` page reports:

- Total users
- Users with document, conversation-message, or feedback activity in the last 30 days
- Uploaded and processed documents
- Failed processing
- Questions
- AI responses
- Conversations
- Positive and negative feedback counts and ratio

These are derived from SQLite records; "active" does not mean login activity because login timestamps are not stored.

Administrators can open `/admin/feedback` to review individual ratings, original questions and answers, cited source snapshots, written comments, and negative feedback categories.

The page supports rating/category/date filters, text search, pagination, a filtered CSV download, daily feedback charts, negative reason summaries, and weekly positive-rating trends.

CSV values are escaped to reduce spreadsheet formula injection risk.

Both feedback-management endpoints are protected by the administrator role; feedback is analyzed only and never automatically changes or trains the model.

## Pipeline Components

| Module | Responsibility |
|---|---|
| `loaders/pdf_loader.py` | Load shared PDF pages into `Document` objects |
| `loaders/document_loader.py` | Load user PDF, DOCX, TXT, and CSV files |
| `ingest.py` | Load PDFs from `data/raw/` and populate Pinecone |
| `splitters/text_splitter.py` | Split PDF pages into overlapping chunks |
| `embeddings/sentence_transformer.py` | Generate embeddings |
| `vectorstores/pinecone_store.py` | Create and query namespaced Pinecone vectors |
| `retrievers/retriever.py` | Retrieve, filter, and fuse semantic/keyword chunks |
| `retrievers/hybrid.py` | Local BM25 keyword index over existing chunks |
| `prompts/rag_prompt.py` | Require answers grounded in document excerpts |
| `pipeline.py` | Build answers and structured chunk citations |
| `reliability.py` | Estimate grounding and check cited numeric evidence |
| `document_studio.py` | Summarize, compare, and cite uploaded PDF excerpts |
| `query.py` | Ask questions against the shared PDF index |
| `app.py` | Authenticated document web interface |

Default retrieval settings: chunk size 500, overlap 50, top-k 5.

Follow-up searches context-augment the current question with recent user prompts only; previous assistant answers remain prompt context but do not influence retrieval.

This deterministic rewrite avoids an additional LLM call and does not add synonym expansion or a separate reranking model.

## Production Deployment (Single Instance)

Use a production WSGI server rather than `python app.py`.

Waitress is included for this purpose and works on Windows:

```powershell
waitress-serve --listen=127.0.0.1:8000 app:app
```

Place a TLS-terminating reverse proxy in front of Waitress. Keep the WSGI port private to that proxy.

Set `SESSION_COOKIE_SECURE=1`, keep `SHOW_PASSWORD_RESET_LINK=0`, and configure `SECRET_KEY`, `ADMIN_EMAIL`, `ADMIN_PASSWORD`, `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`, and `GROQ_API_KEY` through the host's secret manager.

The project does not send reset emails; integrate a mail provider before enabling public self-service password resets.

SQLite and uploaded source files are local persistent data.

Set `DATABASE_PATH` and `USER_STORAGE_DIR` to durable paths on the same host, and back up both locations securely.

Do not deploy on ephemeral storage.

This configuration is single-instance only: it is not suitable for multiple app replicas or shared network filesystems without replacing the local database and file-storage design.

Pinecone stores vectors; it does not replace backups of source files or the application database.

The app adds HSTS only when Flask sees an HTTPS request.

When TLS terminates at a reverse proxy, configure HSTS at that trusted proxy unless the deployment explicitly and safely configures Flask to recognize the proxy's HTTPS scheme.

## Optional `.env` Settings

| Variable | Description |
|---|---|
| `SECRET_KEY` | Signs the login cookie. If omitted, the app creates `data/secret_key`. |
| `GROQ_API_KEY` | Enables Groq-backed document answers. Keep it in the server environment or secret manager, never in frontend code. |
| `GROQ_MODEL` | Primary configured Groq model; defaults to `openai/gpt-oss-20b`. |
| `GROQ_MODELS` | Optional comma-separated list of additional model IDs. Only list models enabled for this Groq account; the chat selector only uses this server-side allowlist. |
| `GROQ_MAX_OUTPUT_TOKENS` | Maximum output-token setting exposed in chat, between 128 and 8192; defaults to 4096. The default per-request output limit is 1024 tokens, or the largest supported choice below the configured cap. |
| `ADMIN_EMAIL` | Creates the first administrator if that email does not already exist. |
| `ADMIN_PASSWORD` | Administrator password; must be at least 8 characters. |
| `SHOW_PASSWORD_RESET_LINK` | Defaults to 0. Set to 1 only for local development to display reset links; never enable it on a public deployment. |
| `PASSWORD_RESET_MINUTES` | Reset link lifetime, default 30. |
| `DATABASE_PATH` | Overrides the SQLite file location. |
| `USER_STORAGE_DIR` | Overrides the uploaded-document directory; use an absolute, persistent path in production. |
| `TOP_K` | Final number of chunks supplied to the answer prompt, from 1 to 20; defaults to 5. Hybrid retrieval requests up to four times this value from each candidate source before rank fusion. |
| `SESSION_COOKIE_SECURE` | Set to 1 when serving over HTTPS so browsers only send the login cookie over secure connections. The default is 0 for local HTTP. |

Authentication responses use no-store caching, prevent framing and MIME sniffing, and suppress referrer data.

HTTPS requests also receive HSTS.

## Groq 403 Forbidden Troubleshooting

Groq answers with 403 when the API key is not allowed to use the requested model.

When that happens, the app logs the model and retries the next model listed in `GROQ_MODELS` before failing.

List any additional models this account can use:

```env
GROQ_MODELS=openai/gpt-oss-20b,openai/gpt-oss-120b
```

On your hosting platform, confirm that `GROQ_API_KEY` and `GROQ_MODEL` match a model this account is allowed to call.
