# mini-rag

A small FastAPI service for a project-scoped RAG pipeline.

You can upload `.txt` and `.pdf` files to a project, process them into embedded chunks in PostgreSQL/pgvector, and ask questions about those documents. Chat answers are streamed over Server-Sent Events (SSE), use only retrieved evidence, and persist their evidence and citations.

## Quick start

Requirements: Python 3.14+, [uv](https://docs.astral.sh/uv/), and Docker.

```bash
# 1. Install dependencies
uv sync

# 2. Create your environment file and fill in the provider/model settings
cp .env.example .env

# 3. Start PostgreSQL with pgvector
docker compose -f docker/docker-compose.yml up -d

# 4. Apply database migrations
uv run alembic upgrade head

# 5. Run the API
uv run fastapi dev src/mini_rag/main.py
```

Interactive API docs: <http://localhost:8000/docs>

The Docker Compose file is at `docker/docker-compose.yml`. It reads credentials from the root `.env`, exposes PostgreSQL on `localhost:5433`, and stores data in `docker/pgdata`. Stop it with:

```bash
docker compose -f docker/docker-compose.yml down
```

## What it does

1. **Upload** a file to a project.
2. **Process** the file: extract text, split it into chunks, embed the chunks in batches, and store them in PostgreSQL/pgvector.
3. **Chat** with the project: retrieve matching chunks using vector similarity and keyword search, build a grounded prompt, and stream an answer with citations such as `[S1]`.
4. **Persist** the conversation, evidence, answer, citations, token usage, and status.
5. **Inspect** conversation history through read-only API endpoints.

If no usable evidence is found, the endpoint returns the exact refusal message without calling the generation model.

### User experience

```mermaid
flowchart TD
    A["1. Add documents to a project"] --> B["2. Process documents<br/>(split into searchable pieces)"]
    B --> C["3. Ask a question in a conversation"]
    C --> D["4. Find matching passages using<br/>semantic and keyword search"]
    D --> E{"Relevant passages found?"}
    E -- "No" --> F["Reply: cannot answer from these documents<br/>(AI model is not called)"]
    E -- "Yes" --> G["5. Ask the AI model to answer<br/>using only those passages"]
    G --> H["6. Stream the answer to the user<br/>with citations like [S1], [S2]"]
    H --> I["7. Save the question, answer,<br/>evidence, and citations"]
    F --> I
```

### Request lifecycle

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
    API->>Search: Find vector + keyword matches in this project
    Search-->>API: Fused, ranked candidate passages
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

## API overview

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/v1/data/upload/{project_id}` | Upload a file to a project |
| `POST` | `/api/v1/data/process/{project_id}` | Extract, chunk, embed, and store a file |
| `POST` | `/api/v1/{project_id}/chat/stream` | Stream a grounded chat answer |
| `GET` | `/api/v1/{project_id}/conversations` | List conversations for a project |
| `GET` | `/api/v1/{project_id}/conversations/{conversation_id}` | Fetch one conversation's turns |
| `DELETE` | `/api/v1/data/{project_id}/files/{file_id}` | Delete a file and its chunks |
| `DELETE` | `/api/v1/data/{project_id}` | Delete a project and its stored files |
| `GET` | `/api/v1/health` | Health check |

### Error responses

Domain errors return JSON in the form `{ "detail": "..." }` with the appropriate HTTP status. Request validation errors use FastAPI's standard `422` JSON format.

### Upload a file

`POST /api/v1/data/upload/{project_id}` (multipart, field name `file`)

`project_id` accepts letters, digits, `_`, and `-` only. The project is created automatically on the first upload.

Success:

```json
{ "message": "File uploaded successfully", "file_id": "aB3xK9pQ_report.pdf" }
```

| Status | Meaning |
|---|---|
| `400` | Invalid project ID |
| `413` | File too large |
| `415` | Unsupported file type |

Files are stored in `assets/files/{project_id}/`, and a resource record is saved in PostgreSQL. Uploaded filenames are sanitized and prefixed with a random key to prevent collisions.

### Process a file

`POST /api/v1/data/process/{project_id}` (JSON)

```json
{
  "file_id": "aB3xK9pQ_report.pdf",
  "chunk_size": 1000,
  "overlap_size": 200
}
```

| Field | Default | Rules |
|---|---|---|
| `file_id` | required | The `file_id` returned by upload |
| `chunk_size` | `1000` | Must be greater than `0` |
| `overlap_size` | `200` | Must be `>= 0` and smaller than `chunk_size` |

The file is loaded and split, the chunks are embedded in batches, then the chunks and vectors are saved in PostgreSQL. Reprocessing replaces the old chunks only after embedding succeeds, so a provider failure leaves the previous chunks intact.

Success:

```json
{
  "message": "File processed successfully",
  "chunks_count": 22
}
```

| Status | Meaning |
|---|---|
| `400` | Invalid project ID |
| `404` | Project or file not found |
| `415` | File type cannot be processed |
| `422` | Invalid request body, or no content could be extracted |
| `502` | Embedding provider request failed |

### Stream a grounded chat answer

`POST /api/v1/{project_id}/chat/stream`

Request body:

```json
{
  "query": "What is the reimbursement limit?",
  "conversation_id": "optional-existing-conversation-uuid"
}
```

- `query` is trimmed and must be `1`–`CHAT_MAX_QUERY_CHARS` characters (default `10000`).
- Extra request fields are rejected.
- Omit `conversation_id` to start a new conversation.
- When `conversation_id` is provided, it must belong to the path project.

The response is `Content-Type: text/event-stream`. Headers include:

- `X-Answer-Attempt-Id: <uuid>`
- `X-Accel-Buffering: no`
- `Cache-Control: no-cache`

The endpoint retrieves candidates from this project's chunks using hybrid search: vector similarity filtered by `CHAT_RETRIEVAL_MIN_SIMILARITY`, plus PostgreSQL keyword search, fused with reciprocal rank fusion (RRF). It selects up to `CHAT_EVIDENCE_MAX_ITEMS` items and `CHAT_EVIDENCE_MAX_CHARS` characters of non-empty evidence, saves all candidates plus the selected subset, and streams the answer.

#### SSE events

Each event contains one JSON object on a `data:` line:

| Event | When | Payload |
|---|---|---|
| `start` | Always first | `conversation_id`, `user_message_id`, `answer_attempt_id` |
| `evidence` | Always | `items`: selected evidence objects (`marker`, `chunk_id`, `source_id`, `title`, `url`, `snippet`, `locator`) |
| `token` | Zero or more | `text`: next answer fragment |
| `error` | Zero or more, non-terminal | `code`, `retryable` |
| `done` | Always last | `assistant_message_id`, `answer_attempt_id`, `status`, `finish_reason`, `citation_status` |

Example stream:

```text
event: start
data: {"conversation_id":"...","user_message_id":"...","answer_attempt_id":"..."}

event: evidence
data: {"items":[{"marker":"S1","chunk_id":"...","source_id":"...","title":"handbook.pdf","url":null,"snippet":"...","locator":"page 3"}]}

event: token
data: {"text":"The limit is ... [S1]"}

event: done
data: {"assistant_message_id":"...","answer_attempt_id":"...","status":"answered","finish_reason":"stop","citation_status":"verified"}
```

#### Chat behavior

- **Grounded answers:** the prompt tells the model to answer only from the provided evidence, cite claims with `[S1]`-style markers, and refuse if the evidence does not support an answer.
- **Hybrid retrieval:** vector matches use cosine similarity (`1 - distance >= CHAT_RETRIEVAL_MIN_SIMILARITY`). Keyword matches use PostgreSQL full-text search (`english` configuration, `websearch_to_tsquery`, `ts_rank_cd`). Both result lists are fetched up to `CHAT_RETRIEVAL_LIMIT` and merged with RRF: `sum(1 / (CHAT_RRF_K + rank))`, ranked by fused score.
- **Evidence ranks:** saved candidate evidence records the chunk's `vector_rank`, `keyword_rank`, and `rrf_score`. A chunk can be keyword-only if it appears only in full-text results; vector-only chunks below the similarity threshold are dropped. Retrieval version is `hybrid-rrf-v1`.
- **Code-level refusal:** if no evidence is selected, the generation model is not called. The service streams `Not found on the provided documents.` and saves an attempt with status `refused`.
- **Citations:** valid in-range markers are saved as citation snapshots and make `citation_status=verified`. Missing or invalid markers make it `failed`; valid markers in the same answer are still saved.
- **Conversation history:** only completed `answered` and `refused` turns are included in later prompts. The current in-flight turn and incomplete/failed turns are excluded.
- **Attempt metadata:** each attempt stores provider, model ID, prompt/retrieval versions, token counts when supplied, status, and error code.
- **Pre-stream vs. in-stream errors:** errors before the stream begins (invalid project, missing conversation, embedding failure, etc.) return a normal JSON HTTP error. Once the SSE stream has started, provider failures appear as an `error` event followed by `done`.

#### Attempt and citation statuses

| Status | Meaning |
|---|---|
| `answered` | Model produced a completed answer |
| `refused` | No evidence was selected; refusal message was streamed |
| `incomplete` | Stream failed or disconnected after partial text was produced |
| `failed` | No usable answer text was produced, or persistence failed |

Citation status is `verified` or `failed` for answered turns (`pending` in storage while an attempt is running). The `done` event reports `citation_status` only for answered turns.

#### Error codes and HTTP status codes

| Status | Meaning |
|---|---|
| `400` | Invalid project ID |
| `404` | Project or conversation not found |
| `422` | Invalid request body |
| `500` | LLM not configured, non-retryable pre-stream failure, or internal failure |
| `503` | Retryable pre-stream LLM failure |

Stream `error` events use stable codes such as `llm_not_configured`, `llm_auth_failed`, `llm_rate_limited`, `llm_timeout`, `llm_upstream_error`, `llm_invalid_response`, `llm_empty_response`, `llm_incomplete_stream`, `llm_content_filtered`, `client_disconnected`, `chat_internal_error`, and `chat_persist_failed`.

#### Persistence and failure handling

- The user message and a running attempt are saved before retrieval begins.
- Selected evidence and all retrieval candidates are persisted on the attempt.
- Final answer, citations, token usage, and terminal status are saved in one transaction.
- If persistence fails, the attempt is marked `failed` and `chat_persist_failed` is returned.
- If the client disconnects, a shielded persistence task records partial text as `incomplete`, or no text as `failed` with `client_disconnected`. The wait is bounded to 10 seconds; a slow task continues in the background.
- Assistant-message insertion retries up to 3 times on a message-position conflict.

#### Long conversations

Before answering, the service compacts older successful turns when the uncompacted window exceeds `CHAT_COMPACTION_TRIGGER_MESSAGES` or `CHAT_COMPACTION_TRIGGER_TOKENS`. Older turns are summarized incrementally while the newest `CHAT_COMPACTION_KEEP_MESSAGES` messages stay verbatim. Summaries are best-effort and fall back to the recent window if summarization fails. A `summary_through_position` watermark prevents stale summaries from overwriting newer conversation state.

See [Current limitations](#current-limitations) for endpoint scope.

### List conversations

`GET /api/v1/{project_id}/conversations?limit=20&offset=0`

Returns conversations for the project, newest first, with message counts. `limit` is `1`–`100` (default `20`); `offset` is `>= 0` (default `0`).

```json
{
  "project_id": "my-project",
  "limit": 20,
  "offset": 0,
  "conversations": [
    {
      "conversation_id": "c73f...",
      "created_at": "2026-12-20T12:00:00Z",
      "summary": null,
      "summary_through_position": null,
      "message_count": 2
    }
  ]
}
```

| Status | Meaning |
|---|---|
| `400` | Invalid project ID |
| `404` | Project not found |
| `422` | Invalid pagination |

### Get conversation history

`GET /api/v1/{project_id}/conversations/{conversation_id}`

Returns the conversation and its persisted turns ordered by user-message position. Each turn includes the answer attempt status/metadata, the user and optional assistant messages, and citation snapshots. Failed or incomplete attempts are included; `assistant_message` is `null` when no assistant message was saved.

```json
{
  "conversation_id": "c73f...",
  "project_id": "my-project",
  "created_at": "2026-12-20T12:00:00Z",
  "summary": null,
  "summary_through_position": null,
  "turns": [
    {
      "attempt_id": "a18e...",
      "status": "answered",
      "error_code": null,
      "citation_status": "verified",
      "provider": "openai",
      "model_id": "gpt-test",
      "prompt_tokens": 120,
      "completion_tokens": 18,
      "created_at": "2026-12-20T12:00:01Z",
      "finished_at": "2026-12-20T12:00:03Z",
      "user_message": {
        "id": "u1...",
        "position": 0,
        "role": "user",
        "content": "What is the reimbursement limit?",
        "created_at": "2026-12-20T12:00:01Z",
        "sources": null
      },
      "assistant_message": {
        "id": "m2...",
        "position": 1,
        "role": "assistant",
        "content": "The limit is 100 dollars [S1].",
        "created_at": "2026-12-20T12:00:03Z",
        "sources": [
          {
            "marker": "S1",
            "chunk_id": "...",
            "source_id": "...",
            "title": "handbook.pdf",
            "url": null,
            "snippet": "...",
            "locator": "page 3"
          }
        ]
      },
      "citations": [
        {
          "marker": "S1",
          "citation_order": 1,
          "chunk_id": "...",
          "title": "handbook.pdf",
          "url": null,
          "locator": "page 3",
          "chunk_text": "..."
        }
      ]
    }
  ]
}
```

| Status | Meaning |
|---|---|
| `400` | Invalid project ID |
| `404` | Project not found, or conversation not found in this project |
| `422` | Invalid conversation UUID |

The conversation must belong to the path project; cross-project IDs return `404`.

### Delete a file

`DELETE /api/v1/data/{project_id}/files/{file_id}`

Removes the resource and its chunks from PostgreSQL, and removes the file from storage.

| Status | Meaning |
|---|---|
| `204` | Deleted |
| `400` | Invalid project ID |
| `404` | Project or file not found |

### Delete a project

`DELETE /api/v1/data/{project_id}`

Removes the project and its data from PostgreSQL, and deletes its storage folder.

| Status | Meaning |
|---|---|
| `204` | Deleted |
| `400` | Invalid project ID |
| `404` | Project not found |

## Configuration

Settings are read from `.env`; see `.env.example` for defaults and required values.

### Files and database

| Variable | Description | Default / example |
|---|---|---|
| `FILE_ALLOWED_TYPES` | Allowed MIME types as a JSON list | `["application/pdf","text/plain"]` |
| `FILE_MAX_SIZE` | Max upload size in MB | `10` |
| `FILE_DEFAULT_CHUNK_SIZE` | Bytes read per chunk while saving | `524288` |
| `POSTGRES_USER` | PostgreSQL username | `postgres` |
| `POSTGRES_PASSWORD` | PostgreSQL password | `password` |
| `POSTGRES_HOST` | PostgreSQL host | `localhost` |
| `POSTGRES_PORT` | PostgreSQL port | `5433` |
| `POSTGRES_DB` | PostgreSQL database name | `mini_rag` |

### LLM and embeddings

| Variable | Description | Default / example |
|---|---|---|
| `GENERATION_BACKEND` | Generation provider | `openai` |
| `EMBEDDING_BACKEND` | Embedding provider | `openai` |
| `OPENAI_API_KEY` | API key for the OpenAI-compatible provider | required |
| `OPENAI_BASE_URL` | Base URL for an OpenAI-compatible provider | optional; blank for OpenAI |
| `GENERATION_MODEL_ID` | Chat model used for answers and summaries | required |
| `EMBEDDING_MODEL_ID` | Embedding model used for chunks and queries | required |
| `EMBEDDING_SIZE` | Vector dimension; must match the model and DB column | `2048` |
| `EMBEDDING_BATCH_SIZE` | Texts per embedding request | `50` |
| `GENERATION_DEFAULT_MAX_TOKENS` | Default max output tokens | `1000` |
| `GENERATION_DEFAULT_TEMPERATURE` | Default sampling temperature | `0.1` |

### Retrieval, evidence, and compaction

| Variable | Description | Default |
|---|---|---|
| `CHAT_RETRIEVAL_LIMIT` | Candidates fetched per retriever (vector and keyword) | `50` |
| `CHAT_RETRIEVAL_MIN_SIMILARITY` | Minimum cosine similarity (`-1` to `1`) for vector candidates | `0.25` |
| `CHAT_RRF_K` | RRF rank constant (`> 0`) used to fuse vector and keyword results | `60` |
| `CHAT_EVIDENCE_MAX_ITEMS` | Max evidence items selected for the prompt | `8` |
| `CHAT_EVIDENCE_MAX_CHARS` | Max total evidence characters in the prompt | `6000` |
| `CHAT_EVIDENCE_SNIPPET_CHARS` | Max snippet length in evidence events | `500` |
| `CHAT_MAX_QUERY_CHARS` | Max trimmed query length | `10000` |
| `CHAT_COMPACTION_TRIGGER_MESSAGES` | Uncompacted message count that triggers summarization | `100` |
| `CHAT_COMPACTION_TRIGGER_TOKENS` | Estimated uncompacted tokens that trigger summarization | `6000` |
| `CHAT_COMPACTION_KEEP_MESSAGES` | Newest messages kept verbatim after compaction | `12` |
| `CHAT_COMPACTION_CHUNK_TOKENS` | Token budget per incremental summary chunk | `2000` |
| `CHAT_COMPACTION_MAX_CHUNKS` | Max summary chunks; above this, use the recent window | `8` |
| `CHAT_SUMMARY_MAX_TOKENS` | Max output tokens per summary call | `1000` |
| `CHAT_CHARS_PER_TOKEN` | Characters-per-token estimate for budgeting | `4` |

`CHAT_COMPACTION_KEEP_MESSAGES` must be smaller than `CHAT_COMPACTION_TRIGGER_MESSAGES`.

## Embeddings

- `EmbeddingService` batches texts by `EMBEDDING_BATCH_SIZE` and checks each returned vector length against `EMBEDDING_SIZE`.
- Vectors are stored in `chunks.chunk_embedding`, a nullable `vector(2048)` column.
- Changing `EMBEDDING_MODEL_ID` to a model with a different dimension requires a migration and reprocessing existing files.

## Current limitations

- Chat is streaming-only; there is no non-streaming chat endpoint.
- Conversation history endpoints are read-only; there are no endpoints to rename or delete conversations.
- Keyword search uses PostgreSQL's `english` text-search configuration.
- The service does not include authentication or multi-tenant access control.

## Tests

```bash
uv run python -m unittest discover -s tests -v
```

## Project structure

```text
src/mini_rag/
├── api/            # routers (health, data, chat, conversations), dependencies
├── core/           # settings, database, exceptions, error codes
├── llm/            # LLMInterface, OpenAI provider, factory, enums
├── models/         # projects, resources, chunks, conversations, messages,
│                   #   answer attempts, evidence, citations
├── repositories/   # database access for models (including hybrid search)
├── schemas/        # request/response models (Pydantic)
├── services/       # file, resource, project, process, embedding, retrieval,
│                   #   compaction, evidence, prompt, citations, chat, history
└── main.py         # FastAPI app and lifespan

migrations/         # Alembic migrations
docker/             # PostgreSQL/pgvector Compose setup
tests/              # unittest suite
```

## Roadmap

- [x] Upload files per project
- [x] Process uploaded files (load + chunk)
- [x] Persist projects, resources, and chunks in Postgres
- [x] Delete files and projects
- [x] Embeddings + vector store
- [x] Retrieval + grounded streaming answer generation
- [x] Conversation compaction and citation persistence
- [x] Conversation history retrieval endpoint
- [x] Hybrid retrieval and similarity thresholds
