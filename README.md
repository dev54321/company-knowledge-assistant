# Company Knowledge Assistant

Ask questions in plain English about a company's internal documents and get answers grounded in those documents, with sources.

The sample data is for **Acme Financial, Inc.**, a fictional US company. The policies and dollar limits are made up and are not legal, tax, or HR advice.

## How it works

1. **Ingest:** PDF, Word, Markdown, and text files under `data/` are split into chunks, embedded with OpenAI `text-embedding-3-small`, and stored in PostgreSQL with pgvector (HNSW index).
2. **Retrieve:** the question is matched against the stored chunks, optionally limited to one category such as policies or FAQs.
3. **Rerank:** Cohere keeps the 3 most relevant chunks.
4. **Answer:** `gpt-4o-mini` answers from those chunks only, or says "I don't know."

Built with FastAPI, LangChain, PostgreSQL/pgvector, Redis, Cohere, RAGAS, and Docker Compose.

## Run it

You need Docker, an OpenAI API key, and a Cohere API key.

```bash
cp .env.example .env        # then add your two keys
docker compose up --build
```

Open http://localhost:8000, click **Ingest Data**, wait for "Succeeded", then ask:

- What is the hotel limit per night in New York?
- What is the daily meal limit for domestic travel?
- How many PTO days can I carry forward?

Stop it with `docker compose down`, or `docker compose down -v` to delete the stored data too.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/ingest` | Start ingestion in the background |
| `GET` | `/ingest/status` | Ingestion progress and result |
| `POST` | `/ask` | `{"question": "...", "category": "policies"}` (`category` is optional) |
| `GET` | `/health` | App and database check |

## Evaluate

`seed/qna_test.json` has 25 questions with reference answers, including one the documents can't answer. With the app running and the data ingested:

```bash
docker compose exec app python -m app.eval_ragas
```

This reports faithfulness, answer relevancy, context precision, and context recall. It makes paid OpenAI and Cohere calls.

## Design choices

- **Exact-match answer cache.** Prompts share most of their text, so a semantic cache can return the answer to a different question, such as the domestic limit for an international one. The cache key is the full prompt, so changed documents never serve old answers.
- **Repeatable ingestion.** Chunk IDs are derived from their content. Ingesting again updates rows instead of duplicating them, and removes chunks from edited or deleted files.

## Limitations

- No login or per-user document permissions. Run it locally, not on the public internet.
- Text in scanned PDFs is not read (no OCR).
