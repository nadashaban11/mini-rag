# mini-rag

A small FastAPI service for a RAG pipeline.
It uploads files into project-scoped folders, loads and splits them into chunks, embeds the chunks in batches, stores resources and chunks (with vectors) in Postgres using pgvector, and answers questions over them with a grounded streaming chat endpoint.

## Features
- Upload files per project: `POST /api/v1/data/upload/{project_id}`
- Process an uploaded file (load + chunk + embed + store): `POST /api/v1/data/process/{project_id}`
- Delete a file: `DELETE /api/v1/data/{project_id}/files/{file_id}`
- Delete a whole project: `DELETE /api/v1/data/{project_id}`
- Grounded streaming chat: `POST /api/v1/{project_id}/chat/stream`
- Vector-only retrieval over project chunks with persisted evidence and citation snapshots
- Code-level refusal when no evidence is selected, with prompt-level refusal instructions otherwise
- Incremental conversation compaction with a persisted summary watermark
- Supported types for processing: `.txt` and `.pdf`
- Projects, resources, and chunks persisted in Postgres
- Chunk embeddings generated in batches via the configured LLM provider
- Embeddings stored in a pgvector `vector(2048)` column
- Reprocessing a file replaces its old chunks and embeddings
- Validation of file type and size (configurable)
- Safe filenames: sanitized and prefixed with a random key to avoid collisions
- Consistent JSON errors via domain exceptions
- Health check: `GET /api/v1/health`

## Requirements
- Python 3.14+
- [uv](https://docs.astral.sh/uv/)
- [Docker](https://docs.docker.com/get-docker/) (for PostgreSQL with pgvector)

## Setup
```bash
uv sync
cp .env.example .env
```

## Database
Start Postgres (uses `pgvector/pgvector:pg16`) from the folder containing `docker-compose.yml`:
```bash
docker compose up -d
```
It reads `POSTGRES_USER`, `POSTGRES_PASSWORD` and `POSTGRES_DB` from the root `.env`, and is exposed on `localhost:5433`. Data is persisted in `./pgdata`.

Apply migrations (this also enables the `vector` extension):
```bash
uv run alembic upgrade head
```

To stop it:
```bash
docker compose down
```

## Configuration (`.env`)

### Files and database
| Variable | Description | Example |
|---|---|---|
| `FILE_ALLOWED_TYPES` | Allowed MIME types (JSON list) | `["application/pdf","text/plain"]` |
| `FILE_MAX_SIZE` | Max upload size in MB | `10` |
| `FILE_DEFAULT_CHUNK_SIZE` | Bytes read per chunk while saving | `524288` |
| `POSTGRES_USER` | Postgres username (also used by the Docker container) | `postgres` |
| `POSTGRES_PASSWORD` | Postgres password (also used by the Docker container) | `password` |
| `POSTGRES_DB` | Database name, created automatically on first start | `mini_rag` |

### LLM and embeddings
| Variable | Description | Example |
|---|---|---|
| `GENERATION_BACKEND` | Generation provider | `openai` |
| `EMBEDDING_BACKEND` | Embedding provider | `openai` |
| `OPENAI_API_KEY` | API key for the OpenAI-compatible provider | — |
| `OPENAI_BASE_URL` | Base URL for the provider; leave blank for OpenAI | — |
| `GENERATION_MODEL_ID` | Chat model used for answer generation | — |
| `EMBEDDING_MODEL_ID` | Embedding model used for chunks and queries | — |
| `EMBEDDING_SIZE` | Vector dimension; must match the model **and** the DB column | `2048` |
| `EMBEDDING_BATCH_SIZE` | Number of texts sent per embedding request | `50` |
| `GENERATION_DEFAULT_MAX_TOKENS` | Default max output tokens | `1000` |
| `GENERATION_DEFAULT_TEMPERATURE` | Default sampling temperature | `0.1` |

### Chat retrieval, evidence, and compaction
| Variable | Description | Default |
|---|---|---|
| `CHAT_RETRIEVAL_LIMIT` | Vector candidates fetched per query | `50` |
| `CHAT_EVIDENCE_MAX_ITEMS` | Max evidence items selected for the prompt | `8` |
| `CHAT_EVIDENCE_MAX_CHARS` | Max total evidence characters in the prompt | `6000` |
| `CHAT_EVIDENCE_SNIPPET_CHARS` | Max snippet length streamed in evidence events | `500` |
| `CHAT_MAX_QUERY_CHARS` | Max trimmed query length | `10000` |
| `CHAT_COMPACTION_TRIGGER_MESSAGES` | Uncompacted message count that triggers summarization | `100` |
| `CHAT_COMPACTION_TRIGGER_TOKENS` | Estimated uncompacted tokens that trigger summarization | `6000` |
| `CHAT_COMPACTION_KEEP_MESSAGES` | Newest messages kept raw after compaction | `12` |
| `CHAT_COMPACTION_CHUNK_TOKENS` | Token budget per incremental summary chunk | `2000` |
| `CHAT_COMPACTION_MAX_CHUNKS` | Max summary chunks per compaction; above this, fall back to recent window | `8` |
| `CHAT_SUMMARY_MAX_TOKENS` | Max output tokens per summary call | `1000` |
| `CHAT_CHARS_PER_TOKEN` | Characters-per-token estimate for budgeting | `4` |

`CHAT_COMPACTION_KEEP_MESSAGES` must be smaller than `CHAT_COMPACTION_TRIGGER_MESSAGES`.

## Run
```bash
uv run fastapi dev src/mini_rag/main.py
```
Interactive docs: http://localhost:8000/docs

## API

### Upload a file
`POST /api/v1/data/upload/{project_id}` (multipart, field name `file`)

`project_id` accepts letters, digits, `_` and `-` only. The project is created automatically on first upload.

Success:
```json
{ "message": "File uploaded successfully", "file_id": "aB3xK9pQ_report.pdf" }
```

| Status | Meaning |
|---|---|
| 400 | Invalid project ID |
| 413 | File too large |
| 415 | Unsupported file type |

Files are stored in `assets/files/{project_id}/`, and a resource record is saved in Postgres.

### Process a file
`POST /api/v1/data/process/{project_id}` (JSON)

Request:
```json
{
  "file_id": "aB3xK9pQ_report.pdf",
  "chunk_size": 1000,
  "overlap_size": 200
}
```

| Field | Default | Rules |
|---|---|---|
| `file_id` | required | the `file_id` returned by upload |
| `chunk_size` | `1000` | must be greater than 0 |
| `overlap_size` | `200` | must be >= 0 and smaller than `chunk_size` |

The file is loaded and split, the chunks are embedded in batches, then the chunks and vectors are saved in Postgres. If the file was processed before, its old chunks are deleted first — but only after embedding succeeds, so a provider failure leaves the previous chunks intact.

Success:
```json
{
  "message": "File processed successfully",
  "chunks_count": 22
}
```

| Status | Meaning |
|---|---|
| 400 | Invalid project ID |
| 404 | Project or file not found |
| 415 | File type cannot be processed |
| 422 | Invalid request body, or no content could be extracted |
| 502 | Embedding provider request failed |

### Stream a grounded chat answer
`POST /api/v1/{project_id}/chat/stream` (JSON, `Content-Type: text/event-stream`)

Request (extra fields are rejected; `query` is trimmed and must be 1–`CHAT_MAX_QUERY_CHARS` characters, default 10000):
```json
{
  "query": "What is the reimbursement limit?",
  "conversation_id": "optional-existing-conversation-uuid"
}
```

Omit `conversation_id` to start a new conversation. When provided, it must belong to the path project. The endpoint retrieves vector candidates from the project's chunks only, selects up to `CHAT_EVIDENCE_MAX_ITEMS` / `CHAT_EVIDENCE_MAX_CHARS` of non-empty evidence, persists all candidates and the selected subset, and then streams the answer.

Response headers include `X-Answer-Attempt-Id: <uuid>` and `X-Accel-Buffering: no`.

Server-Sent Events (one JSON object per `data:` line):
```
event: start
data: {"conversation_id":"...","user_message_id":"...","answer_attempt_id":"..."}

event: evidence
data: {"items":[{"marker":"S1","chunk_id":"...","source_id":"...","title":"handbook.pdf","url":null,"snippet":"...","locator":"page 3"}]}

event: token
data: {"text":"The limit is ... [S1]"}

event: done
data: {"assistant_message_id":"...","answer_attempt_id":"...","status":"answered","finish_reason":"stop","citation_status":"verified"}
```
`error` events are non-terminal and carry `{"code": "...", "retryable": true|false}`; `done` is always the final event. Attempt statuses are `answered`, `refused`, `incomplete`, or `failed`. Citation statuses are `verified` or `failed` (and `pending` in storage before finalization).

Behavior:
- If no evidence is selected, the service does not call the generation model. It streams the exact refusal sentence and persists the turn with status `refused`.
- If evidence is selected, the prompt instructs the model to answer only from evidence, cite `[S1]`-style markers, and refuse if unsupported.
- Answers with valid in-range markers are persisted as citation snapshots (`citation_status=verified`); missing or invalid markers yield `failed`, while valid markers from the same answer are still stored.
- Versions are stored on each attempt (`provider`, `model_id`, `prompt_version`, `retrieval_version`, token counts when supplied by the provider).
- History uses only completed `answered`/`refused` attempts and excludes the current in-flight turn. Conversations are compacted incrementally when the uncompacted window exceeds the message or token trigger; the persisted summary tracks a `summary_through_position` watermark and stale summaries are discarded. Compaction is best-effort and falls back to the recent window.
- If the client disconnects or the request is cancelled, a shielded persistence task (bounded 10s wait, continuing in background on timeout) records partial text as `incomplete` or no text as `failed` with `client_disconnected`. Normal answers retry assistant-message insertion up to 3 times on a message-position conflict.

| Status | Meaning |
|---|---|
| 400 | Invalid project ID |
| 404 | Project or conversation not found |
| 422 | Invalid request body |
| 500 | LLM not configured, non-retryable pre-stream LLM failure, or internal failure |
| 503 | Retryable pre-stream LLM failure |

### Delete a file
`DELETE /api/v1/data/{project_id}/files/{file_id}`

Removes the resource (and its chunks) from Postgres and the file from storage.

| Status | Meaning |
|---|---|
| 204 | Deleted |
| 400 | Invalid project ID |
| 404 | Project or file not found |

### Delete a project
`DELETE /api/v1/data/{project_id}`

Removes the project and its data from Postgres, and deletes its storage folder.

| Status | Meaning |
|---|---|
| 204 | Deleted |
| 400 | Invalid project ID |
| 404 | Project not found |

## Current flow

### What the user experiences

```mermaid
flowchart TD
    A["1. Add documents to a project"] --> B["2. Process documents<br/>(split into searchable pieces)"]
    B --> C["3. Ask a question in a conversation"]
    C --> D["4. Find relevant passages in<br/>that project's documents"]
    D --> E{"Relevant passages found?"}
    E -- "No" --> F["Reply: cannot answer from these documents<br/>(AI model is not called)"]
    E -- "Yes" --> G["5. Ask the AI model to answer<br/>using only those passages"]
    G --> H["6. Stream the answer to the user<br/>with citations like [S1], [S2]"]
    H --> I["7. Save the question, answer,<br/>evidence, and citations"]
    F --> I
```

### Behind the scenes

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant API as Chat API
    participant DB as Database
    participant Search as Document search
    participant AI as AI model

    User->>API: Ask a question (optional conversation ID)
    API->>DB: Save question and start answer record
    API->>DB: Load summary and previous successful turns
    API->>Search: Find similar passages in this project
    Search-->>API: Candidate passages
    API->>DB: Save candidate passages and selected evidence
    alt No evidence selected
        API-->>User: Stream refusal message (no AI call)
        API->>DB: Save refused answer
    else Evidence selected
        API->>AI: Send question + evidence + conversation context
        AI-->>API: Stream answer text
        API-->>User: Stream answer tokens
        API->>DB: Save answer, citations, status, token usage
    end
    API-->>User: Done event
    Note over API,DB: If the user disconnects, partial text is saved as incomplete, or failed when no text was produced.
```

Long conversations are compacted in the background of the request preparation step: older successful turns are summarized, while the newest turns remain verbatim so the AI model stays within its context budget.

## Embeddings
- `EmbeddingService` splits texts into batches (`EMBEDDING_BATCH_SIZE`) and validates every returned vector's length against `EMBEDDING_SIZE`.
- Vectors are stored in `chunks.chunk_embedding`, a nullable `vector(2048)` column.
- Changing `EMBEDDING_MODEL_ID` to a model with a different dimension requires a migration and reprocessing existing files.

## Tests
```bash
uv run python -m unittest discover -s tests -v
```

## Structure
```
├── api/            # routers (health, data, chat), dependencies
├── core/           # settings, database, exceptions, error codes
├── llm/            # LLMInterface (streaming), OpenAI provider, factory, enums
├── models/         # SQLAlchemy models (Project, Resource, Chunk,
│                   #   Conversation, Message, AnswerAttempt, evidence, citations)
├── repositories/   # DB access for projects, resources, chunks, conversations,
│                   #   messages, attempts, evidence, citations
├── schemas/        # request models (pydantic)
├── services/       # FileService, ResourceService, ProjectService,
│                   #   ProcessService, EmbeddingService, RetrievalService,
│                   #   CompactionService, ChatService, evidence/prompt/citations
├── migrations/     # Alembic migrations (pgvector, conversations/messages, attempts)
└── tests/          # unittest suite
```

## Roadmap
- [x] Upload files per project
- [x] Process uploaded files (load + chunk)
- [x] Persist projects, resources, and chunks in Postgres
- [x] Delete files and projects
- [x] Embeddings + vector store
- [x] Retrieval + grounded streaming answer generation
- [x] Conversation compaction and citation persistence