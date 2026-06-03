# RAG System — Overall Architecture

## Requirements

- **Scale**: Ingest 1000s of documents
- **Document Types**: PDF, Markdown, HTML (expandable to PPTX, DOCX, TXT, etc.)
- **Embedding Model**: Swappable, re-runnable
- **LLM**: Local LLM or LLM Gateway (OpenAI-compatible SDK — Ollama, LM Studio, vLLM, etc.)
- **Language**: Rust

---

## High-Level Architecture

At a conceptual level, the system has two distinct pipelines that share a vector store as the central artifact.

**Ingestion Pipeline** — runs offline (or on-demand), processes raw documents into stored embeddings.

**Query Pipeline** — runs online, takes a user query, retrieves relevant chunks, and generates an answer via LLM.

```
Documents → [Ingestion Pipeline] → Vector Store ← [Query Pipeline] ← User Query
                                                          ↓
                                                         LLM → Response
```

---

## Core Components

### 1. Document Loader (pluggable per format)

A Rust trait with one implementation per document type. Each loader is responsible for two things: extracting raw text and extracting metadata (title, author, source URL, page numbers, section headers, etc.).

The pluggable architecture means adding PPTX or DOCX later is just a new struct implementing the same trait — no changes to the rest of the system.

Parsing libraries:
- **PDF**: `pdf-extract`, `lopdf`, or `pdfium` via FFI
- **Markdown**: `pulldown-cmark`
- **HTML**: `scraper` or `html2text`

### 2. Chunker

After extraction, documents are split into chunks before embedding. The chunker is also a trait, because chunking strategy has a significant impact on retrieval quality.

Strategies:
- **Fixed-size with overlap** — e.g. 512 tokens with 64-token overlap. Simple, predictable.
- **Sentence-boundary aware** — respects sentence ends for better coherence.
- **Semantic / heading-aware** — for Markdown/HTML, splits on `##` headings or `<section>` tags.
- **Recursive** — tries larger splits first, falls back to smaller ones.

Chunks carry their metadata forward: source document, page/section, character offsets.

### 3. Embedder (swappable, re-runnable)

The embedder is a trait with two implementation types:

**Local inference** — run a model like `nomic-embed-text`, `bge-m3`, or `all-MiniLM` directly in-process using `candle` (Hugging Face's Rust ML framework) or `ort` (ONNX Runtime bindings).

**Remote / OpenAI-compatible** — call an embedding endpoint via the OpenAI SDK (e.g. Ollama's `/api/embeddings`).

Re-runability is handled by content-addressable storage: every chunk gets a hash of its content + the embedding model ID + model version. When you swap to a new model, the system compares hashes, skips already-embedded chunks for the same model, and only re-embeds what's necessary. Vector store collections are versioned by model so old embeddings remain live while new ones build.

### 4. Vector Store

Stores chunks and their embeddings. Also behind a trait for backend flexibility.

Options with Rust client support:
- **Qdrant** — best Rust-native support, excellent for production
- **pgvector** — convenient if PostgreSQL is already in the stack
- **In-memory HNSW** (`hnsw_rs`) — useful for development/testing, no external dependencies

The vector store holds: the embedding vector, the chunk text, and all metadata. Metadata filtering at retrieval time (by document type, date, source, etc.) is important.

### 5. Retrieval Engine

Given a user query, this component:

1. Embeds the query (using the same embedder as ingestion — end-to-end swappability matters)
2. Runs ANN (approximate nearest neighbor) search against the vector store
3. Optionally applies **hybrid search**: combines dense vector search with sparse BM25/keyword search using `tantivy` (Rust full-text search)
4. Optionally **re-ranks** results using a small cross-encoder model for higher precision

Output is a ranked list of chunks with scores.

### 6. Context Builder

Takes retrieved chunks and assembles a prompt context. Key concerns:
- **Deduplication** — merge or deduplicate chunks from the same document
- **Context window budgeting** — count tokens, fit as many relevant chunks as possible within the LLM's context limit
- **Citation tracking** — preserve source information per chunk so the final answer can include references

### 7. LLM Client

Uses the OpenAI SDK (or `async-openai` crate) pointed at a local-compatible endpoint:
- **Ollama** — local models, OpenAI-compatible API on `localhost:11434`
- **LM Studio** — same pattern, different runtime
- **vLLM** — self-hosted, high-throughput
- **LocalAI** — another self-hosted option

Sends: system prompt + assembled context + user query. Streams back the response.

### 8. Ingestion Orchestrator

Coordinates the ingestion pipeline asynchronously for large document volumes. In Rust with Tokio, this is a bounded channel-based pipeline: loader workers → chunker workers → embedding batcher → vector store upsert. Tracks progress, handles errors, and supports resumability — already-ingested documents (by content hash) are skipped.

---

## Data Model

**Document** — source path/URL, format, content hash, ingestion timestamp, metadata

**Chunk** — document ID, chunk index, text, character offsets, section/page metadata, token count

**Embedding Record** — chunk ID, model ID, model version, vector, content hash (for re-run detection)

---

## Metrics

### Ingestion Metrics
- Documents ingested per second
- Chunks produced per document (watch for outliers)
- Embedding latency per batch (P50/P95/P99)
- Embedding throughput (chunks/sec)
- Failed ingestions and reason breakdown
- Vector store storage growth over time

### Retrieval Metrics
- Query embedding latency
- ANN search latency (P50/P95/P99)
- Number of chunks retrieved per query
- Retrieval score distribution

### RAG Quality Metrics (require evaluation datasets)
- **Faithfulness** — does the answer only make claims supported by the retrieved context?
- **Answer relevance** — does the answer address the question?
- **Context precision** — of the chunks retrieved, how many were actually useful?
- **Context recall** — were all relevant chunks retrieved?

### System Metrics
- Memory usage (embedding models can be large)
- GPU utilization (if running local inference)
- Vector store index size vs. query latency tradeoff
- LLM time-to-first-token and total generation time

---

## Key Design Decisions

**Chunking strategy** has the largest impact on retrieval quality. Plan to tune this early.

**Embedding model selection** determines quality and whether a GPU is required. Models like `bge-m3` or `nomic-embed-text-v1.5` are strong open-weight options.

**Hybrid search** (dense + sparse) consistently outperforms pure vector search on real-world documents. Worth including `tantivy` from the start.

**Re-ranking** is a significant quality multiplier at relatively low added complexity. Plan the slot for it even if not implemented in v1.

**Async-first with Tokio** from day one — both ingestion and query pipelines benefit heavily from concurrency.
