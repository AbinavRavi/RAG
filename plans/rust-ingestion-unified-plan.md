# Unified Rust Ingestion System — Implementation Plan

Merges batch-loading and incremental-loading architectures into a single crate.
Batch handles initial corpus + model swaps (parallel, throughput-first).
Incremental handles periodic updates (serial, delta-focused).
Both share state store, connectors, parsers, traits.

---

## Architecture Overview

```
┌─────────────────────────────────────────┐
│       Unified Ingestion Crate           │
│         (rag-ingestion)                 │
├─────────────────────────────────────────┤
│  batch::BatchLoader          ┌─ Parallel fetch+parse+chunk
│  incremental::IncrementalLoader (serial per-doc, cursor-aware)
│                              │
│  Both use:                   └─ Shared traits, connectors, parsers
│  • SourceConnector (LocalFile, Confluence, mock)
│  • ParserRegistry (Markdown, HTML, PDF)
│  • StateStore (SQLite, in-memory mock)
│  • IngestionPipeline (Chunker → Embedder → VectorStore)
│
│  Registry:
│  • SourceRegistry (run_all, run_one for incremental + cursor)
│  • batch::Coordinator (run batch with force_reembed)
└─────────────────────────────────────────┘
```

---

## Phase 0: Crate Structure

Single `Cargo.toml` (not workspace):

```
rag-ingestion/
  Cargo.toml
  src/
    lib.rs                           # re-exports public API
    error.rs                         # IngestionError, BatchError
    types.rs                         # DocumentRef, RawDocument, IngestionState, etc.
    traits.rs                        # SourceConnector, StateStore, DocumentParser, etc.
    config.rs                        # BatchJobConfig, SourceRegistryConfig
    connectors/
      mod.rs
      local_file.rs
      confluence.rs
      mod.rs (test helpers)
    parsers/
      mod.rs
      markdown.rs
      html.rs
      pdf.rs
      mod.rs (test helpers)
    state/
      mod.rs
      sqlite.rs
      mod.rs (test helpers: MockStateStore)
    batch/
      mod.rs                         # re-exports
      loader.rs                      # BatchLoader struct + run logic
      config.rs                      # BatchJobConfig, BatchJobResult
    incremental/
      mod.rs                         # re-exports
      loader.rs                      # IncrementalLoader struct + run logic
      registry.rs                    # SourceRegistry, run_all, run_one, run_with_cursor
    pipeline/
      mod.rs                         # IngestionPipeline trait, stub impl
    progress.rs                      # indicatif wrappers (used by both loaders)
    main.rs                          # CLI entrypoint (optional; examples/ also fine)
  migrations/
    0001_init.sql
  tests/
    fixtures/
      sample.md
      sample_manifest.json
    integration_batch.rs
    integration_incremental.rs
    integration_both.rs              # test batch then incremental on same state
```

Shared dependencies in one `Cargo.toml`:

```toml
[package]
name = "rag-ingestion"
version = "0.1.0"
edition = "2021"

[dependencies]
tokio          = { version = "1", features = ["full"] }
async-trait    = "0.1"
anyhow         = "1"
thiserror      = "1"
serde          = { version = "1", features = ["derive"] }
serde_json     = "1"
chrono         = { version = "0.4", features = ["serde"] }
sha2           = "0.10"
sqlx           = { version = "0.7", features = ["sqlite", "runtime-tokio", "chrono"] }
walkdir        = "2"
indicatif      = "0.17"
tracing        = "0.1"
tracing-subscriber = { version = "0.3", features = ["env-filter"] }
uuid           = { version = "1", features = ["v4"] }
bytes          = "1"
async-stream   = "0.3"
futures        = "0.3"
reqwest        = { version = "0.11", features = ["json"] }
```

---

## Phase 1: Core Types & Error Handling

### 1.1 — Error types (`src/error.rs`)

```rust
use thiserror::Error;

#[derive(Debug, Error)]
pub enum IngestionError {
    #[error("fetch failed for {doc_id}: {source}")]
    Fetch { doc_id: String, #[source] source: anyhow::Error },

    #[error("parse failed for {doc_id}: {source}")]
    Parse { doc_id: String, #[source] source: anyhow::Error },

    #[error("chunk failed for {doc_id}: {source}")]
    Chunk { doc_id: String, #[source] source: anyhow::Error },

    #[error("embed batch failed: {0}")]
    Embed(#[source] anyhow::Error),

    #[error("vector store upsert failed: {0}")]
    VectorStore(#[source] anyhow::Error),

    #[error("state store error: {0}")]
    StateStore(#[source] anyhow::Error),

    #[error("source error: {0}")]
    Source(#[source] anyhow::Error),

    #[error("unsupported content type: {0}")]
    UnsupportedType(String),
}

pub type Result<T> = std::result::Result<T, IngestionError>;
```

### 1.2 — Core value types (`src/types.rs`)

```rust
use chrono::{DateTime, Utc};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct DocumentRef {
    pub source_id: String,
    pub doc_id: String,
    pub title: String,
    pub last_modified: DateTime<Utc>,
    pub metadata: HashMap<String, serde_json::Value>,
}

#[derive(Debug)]
pub struct RawDocument {
    pub doc_ref: DocumentRef,
    pub content: bytes::Bytes,
    pub content_type: String,
}

#[derive(Debug, Clone)]
pub struct ParsedDocument {
    pub doc_ref: DocumentRef,
    pub sections: Vec<Section>,
}

#[derive(Debug, Clone)]
pub struct Section {
    pub title: Option<String>,
    pub text: String,
    pub page: Option<u32>,
    pub metadata: HashMap<String, serde_json::Value>,
}

#[derive(Debug, Clone)]
pub struct Chunk {
    pub chunk_id: String,
    pub doc_id: String,
    pub source_id: String,
    pub text: String,
    pub metadata: HashMap<String, serde_json::Value>,
}

pub type Embedding = Vec<f32>;

#[derive(Debug, Clone, sqlx::FromRow)]
pub struct IngestionState {
    pub source_id: String,
    pub doc_id: String,
    pub content_hash: String,
    pub embedding_model_id: String,
    pub last_ingested_at: DateTime<Utc>,
    pub status: String,  // "success", "failed", "pending", "deleted"
    pub error: Option<String>,
}
```

---

## Phase 2: Traits (`src/traits.rs`)

All async traits use `async-trait`.

```rust
use async_trait::async_trait;
use futures::stream::BoxStream;
use crate::{types::*, error::IngestionError};

// SourceConnector: handles list + fetch + hash computation
#[async_trait]
pub trait SourceConnector: Send + Sync {
    fn source_id(&self) -> &str;
    fn list_documents<'a>(&'a self, since: Option<DateTime<Utc>>)
        -> BoxStream<'a, crate::Result<DocumentRef>>;
    async fn fetch(&self, doc_ref: &DocumentRef) -> crate::Result<RawDocument>;
    async fn compute_hash(&self, doc_ref: &DocumentRef) -> crate::Result<String> {
        let doc = self.fetch(doc_ref).await?;
        Ok(sha256_hex(&doc.content))
    }
}

// StateStore: tracks dedup + resumability + cursors
#[async_trait]
pub trait StateStore: Send + Sync {
    async fn get(&self, source_id: &str, doc_id: &str)
        -> crate::Result<Option<IngestionState>>;
    async fn upsert(&self, state: &IngestionState) -> crate::Result<()>;
    async fn mark_deleted(&self, source_id: &str, doc_id: &str) -> crate::Result<()>;
    async fn list_by_source(&self, source_id: &str) -> crate::Result<Vec<IngestionState>>;
    async fn get_cursor(&self, source_id: &str) -> crate::Result<Option<DateTime<Utc>>>;
    async fn set_cursor(&self, source_id: &str, cursor: DateTime<Utc>) -> crate::Result<()>;
}

// DocumentParser: content_type dispatch
#[async_trait]
pub trait DocumentParser: Send + Sync {
    fn supported_types(&self) -> &[&str];
    async fn parse(&self, doc: &RawDocument) -> crate::Result<ParsedDocument>;
}

// Chunker: split parsed doc into chunks
pub trait Chunker: Send + Sync {
    fn chunk(&self, doc: &ParsedDocument) -> crate::Result<Vec<Chunk>>;
}

// Embedder: batch embed strings
#[async_trait]
pub trait Embedder: Send + Sync {
    async fn embed_batch(&self, texts: &[String]) -> crate::Result<Vec<Embedding>>;
    fn model_id(&self) -> &str;
}

// VectorStore: upsert chunk+embedding pairs
#[async_trait]
pub trait VectorStore: Send + Sync {
    async fn upsert_batch(&self, items: &[(Chunk, Embedding)]) -> crate::Result<()>;
    async fn delete(&self, doc_id: &str) -> crate::Result<()>;
}

// IngestionPipeline: orchestrates chunk → embed → upsert
#[async_trait]
pub trait IngestionPipeline: Send + Sync {
    async fn process(&self, doc: &ParsedDocument) -> crate::Result<()>;
    async fn delete(&self, doc_id: &str) -> crate::Result<()>;
}
```

---

## Phase 3: Connectors (`src/connectors/`)

### 3.1 — LocalFileConnector

```rust
// src/connectors/local_file.rs
use std::path::PathBuf;
use walkdir::WalkDir;
use crate::*;

pub struct LocalFileConnector {
    directory: PathBuf,
    extensions: Vec<String>,
    source_id_str: String,
}

impl LocalFileConnector {
    pub fn new(directory: PathBuf, extensions: Vec<String>, source_id: String) -> Self {
        Self { directory, extensions, source_id_str: source_id }
    }
}

#[async_trait]
impl SourceConnector for LocalFileConnector {
    fn source_id(&self) -> &str { &self.source_id_str }

    fn list_documents<'a>(&'a self, since: Option<DateTime<Utc>>)
        -> BoxStream<'a, Result<DocumentRef>> {
        let stream = async_stream::try_stream! {
            let mut entries: Vec<_> = WalkDir::new(&self.directory)
                .into_iter()
                .filter_map(|e| e.ok())
                .filter(|e| e.file_type().is_file())
                .filter(|e| {
                    let ext = e.path().extension().and_then(|e| e.to_str()).unwrap_or("");
                    self.extensions.iter().any(|x| x.trim_start_matches('.') == ext)
                })
                .collect();
            entries.sort_by_key(|e| e.path().to_owned());

            for entry in entries {
                let path = entry.path();
                let meta = tokio::fs::metadata(path).await?;
                let mtime: DateTime<Utc> = meta.modified()?.into();
                if let Some(since) = since {
                    if mtime <= since { continue; }
                }
                yield DocumentRef {
                    source_id: self.source_id_str.clone(),
                    doc_id: path.strip_prefix(&self.directory)?
                        .to_string_lossy().into_owned(),
                    title: path.file_stem().and_then(|s| s.to_str())
                        .unwrap_or("").to_string(),
                    last_modified: mtime,
                    metadata: [("absolute_path".into(),
                        serde_json::Value::String(path.to_string_lossy().into_owned()))]
                        .into_iter().collect(),
                };
            }
        };
        Box::pin(stream)
    }

    async fn fetch(&self, doc_ref: &DocumentRef) -> Result<RawDocument> {
        let path = self.directory.join(&doc_ref.doc_id);
        let content = tokio::fs::read(&path).await?;
        let content_type = match path.extension().and_then(|e| e.to_str()) {
            Some("pdf") => "application/pdf",
            Some("md") | Some("mdx") => "text/markdown",
            _ => "application/octet-stream",
        }.to_string();
        Ok(RawDocument {
            doc_ref: doc_ref.clone(),
            content: content.into(),
            content_type,
        })
    }
}
```

### 3.2 — ConfluenceConnector (stub, same structure as in incremental plan)

### 3.3 — MockConnector (behind `#[cfg(test)]`)

```rust
#[cfg(test)]
pub struct MockConnector {
    pub source_id: String,
    pub refs: Vec<DocumentRef>,
    pub content_map: HashMap<String, bytes::Bytes>,
    pub hash_map: HashMap<String, String>,
}

#[cfg(test)]
#[async_trait]
impl SourceConnector for MockConnector {
    fn source_id(&self) -> &str { &self.source_id }
    // ... impl list_documents, fetch, compute_hash with canned data
}
```

---

## Phase 4: State Store (`src/state/`)

### 4.1 — SQLite implementation

```rust
// src/state/sqlite.rs
use sqlx::{SqlitePool, sqlite::SqliteConnectOptions};
use crate::*;

pub struct SqliteStateStore {
    pool: SqlitePool,
}

impl SqliteStateStore {
    pub async fn new(db_path: &str) -> Result<Self> {
        let opts = SqliteConnectOptions::new()
            .filename(db_path)
            .create_if_missing(true);
        let pool = SqlitePool::connect_with(opts).await?;
        sqlx::migrate!("./migrations").run(&pool).await?;
        Ok(Self { pool })
    }
}

#[async_trait]
impl StateStore for SqliteStateStore {
    async fn get(&self, source_id: &str, doc_id: &str)
        -> Result<Option<IngestionState>> {
        let row = sqlx::query_as::<_, IngestionState>(
            "SELECT * FROM ingestion_state WHERE source_id = ? AND doc_id = ?"
        ).bind(source_id).bind(doc_id)
            .fetch_optional(&self.pool).await?;
        Ok(row)
    }

    async fn upsert(&self, state: &IngestionState) -> Result<()> {
        sqlx::query(
            "INSERT INTO ingestion_state
             (source_id, doc_id, content_hash, embedding_model_id, last_ingested_at, status, error)
             VALUES (?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(source_id, doc_id) DO UPDATE SET
               content_hash = excluded.content_hash,
               embedding_model_id = excluded.embedding_model_id,
               last_ingested_at = excluded.last_ingested_at,
               status = excluded.status,
               error = excluded.error"
        ).bind(&state.source_id).bind(&state.doc_id)
            .bind(&state.content_hash).bind(&state.embedding_model_id)
            .bind(state.last_ingested_at).bind(&state.status)
            .bind(&state.error)
            .execute(&self.pool).await?;
        Ok(())
    }

    async fn mark_deleted(&self, source_id: &str, doc_id: &str) -> Result<()> {
        sqlx::query(
            "UPDATE ingestion_state SET status = 'deleted' WHERE source_id = ? AND doc_id = ?"
        ).bind(source_id).bind(doc_id)
            .execute(&self.pool).await?;
        Ok(())
    }

    async fn list_by_source(&self, source_id: &str) -> Result<Vec<IngestionState>> {
        let rows = sqlx::query_as::<_, IngestionState>(
            "SELECT * FROM ingestion_state WHERE source_id = ? AND status != 'deleted'"
        ).bind(source_id)
            .fetch_all(&self.pool).await?;
        Ok(rows)
    }

    async fn get_cursor(&self, source_id: &str) -> Result<Option<DateTime<Utc>>> {
        let row = sqlx::query_scalar::<_, String>(
            "SELECT cursor_at FROM source_cursors WHERE source_id = ?"
        ).bind(source_id)
            .fetch_optional(&self.pool).await?;
        Ok(row.and_then(|s| DateTime::parse_from_rfc3339(&s).ok())
            .map(|dt| dt.with_timezone(&Utc)))
    }

    async fn set_cursor(&self, source_id: &str, cursor: DateTime<Utc>) -> Result<()> {
        sqlx::query(
            "INSERT INTO source_cursors (source_id, cursor_at) VALUES (?, ?)
             ON CONFLICT(source_id) DO UPDATE SET cursor_at = excluded.cursor_at"
        ).bind(source_id).bind(cursor.to_rfc3339())
            .execute(&self.pool).await?;
        Ok(())
    }
}
```

### 4.2 — SQLite schema (`migrations/0001_init.sql`)

```sql
CREATE TABLE IF NOT EXISTS ingestion_state (
    source_id          TEXT NOT NULL,
    doc_id             TEXT NOT NULL,
    content_hash       TEXT NOT NULL,
    embedding_model_id TEXT NOT NULL,
    last_ingested_at   TEXT NOT NULL,
    status             TEXT NOT NULL,
    error              TEXT,
    PRIMARY KEY (source_id, doc_id)
);

CREATE TABLE IF NOT EXISTS source_cursors (
    source_id   TEXT PRIMARY KEY,
    cursor_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_state_status ON ingestion_state(status);
CREATE INDEX IF NOT EXISTS idx_state_model ON ingestion_state(embedding_model_id);
```

---

## Phase 5: Parsers (`src/parsers/`)

### 5.1 — ParserRegistry

```rust
// src/parsers/mod.rs
use std::sync::Arc;
use std::collections::HashMap;
use crate::*;

pub struct ParserRegistry {
    parsers: HashMap<String, Arc<dyn DocumentParser>>,
}

impl ParserRegistry {
    pub fn new() -> Self { Self { parsers: HashMap::new() } }

    pub fn register(&mut self, parser: Arc<dyn DocumentParser>) {
        for &ct in parser.supported_types() {
            self.parsers.insert(ct.to_string(), Arc::clone(&parser));
        }
    }

    pub async fn parse(&self, doc: &RawDocument) -> Result<ParsedDocument> {
        self.parsers
            .get(&doc.content_type)
            .ok_or_else(|| IngestionError::UnsupportedType(doc.content_type.clone()))?
            .parse(doc)
            .await
    }
}
```

### 5.2 — MarkdownParser

```rust
// src/parsers/markdown.rs
pub struct MarkdownParser;

#[async_trait]
impl DocumentParser for MarkdownParser {
    fn supported_types(&self) -> &[&str] { &["text/markdown"] }
    async fn parse(&self, doc: &RawDocument) -> Result<ParsedDocument> {
        let text = String::from_utf8_lossy(&doc.content).into_owned();
        Ok(ParsedDocument {
            doc_ref: doc.doc_ref.clone(),
            sections: vec![Section { title: None, text, page: None, metadata: HashMap::new() }],
        })
    }
}
```

### 5.3 — HtmlParser, PdfParser (stubs)

---

## Phase 6: Batch Loader (`src/batch/`)

### 6.1 — Config & Result

```rust
// src/batch/config.rs
pub struct BatchJobConfig {
    pub job_id: String,
    pub source_id: String,
    pub embedding_model_id: String,
    pub force_reembed: bool,
    pub batch_size: usize,
    pub max_workers: usize,
    pub dry_run: bool,
}

impl BatchJobConfig {
    pub fn new(source_id: &str, embedding_model_id: &str) -> Self {
        Self {
            job_id: uuid::Uuid::new_v4().to_string(),
            source_id: source_id.to_string(),
            embedding_model_id: embedding_model_id.to_string(),
            force_reembed: false,
            batch_size: 64,
            max_workers: 4,
            dry_run: false,
        }
    }
}

pub struct BatchJobResult {
    pub job_id: String,
    pub total_seen: usize,
    pub processed: usize,
    pub skipped: usize,
    pub failed: usize,
    pub duration_seconds: f64,
    pub failures: Vec<(String, String)>,
}
```

### 6.2 — BatchLoader struct & run

```rust
// src/batch/loader.rs
use std::sync::Arc;
use tokio::sync::{mpsc, Semaphore};
use crate::*;

enum WorkerResult {
    Success {
        doc_ref: DocumentRef,
        chunks: Vec<Chunk>,
        content_hash: String,
    },
    Failure {
        doc_ref: DocumentRef,
        error: String,
    },
}

pub struct BatchLoader {
    source: Arc<dyn SourceConnector>,
    parser_registry: Arc<ParserRegistry>,
    state_store: Arc<dyn StateStore>,
    pipeline: Arc<dyn IngestionPipeline>,
    config: BatchJobConfig,
}

impl BatchLoader {
    pub fn new(
        source: Arc<dyn SourceConnector>,
        parser_registry: Arc<ParserRegistry>,
        state_store: Arc<dyn StateStore>,
        pipeline: Arc<dyn IngestionPipeline>,
        config: BatchJobConfig,
    ) -> Self {
        Self { source, parser_registry, state_store, pipeline, config }
    }

    pub async fn run(&self) -> Result<BatchJobResult> {
        let start = std::time::Instant::now();
        let mut stream = self.source.list_documents(None);
        let mut refs = Vec::new();
        while let Some(r) = stream.next().await {
            refs.push(r?);
        }
        let total_seen = refs.len();

        let (to_process, to_skip) = self.partition(&refs).await?;
        let skipped = to_skip.len();

        if self.config.dry_run {
            tracing::info!("Would process {}, skip {}", to_process.len(), skipped);
            return Ok(BatchJobResult {
                job_id: self.config.job_id.clone(),
                total_seen,
                processed: 0,
                skipped,
                failed: 0,
                duration_seconds: start.elapsed().as_secs_f64(),
                failures: vec![],
            });
        }

        let (tx, mut rx) = mpsc::channel::<WorkerResult>(self.config.max_workers * 4);
        let sem = Arc::new(Semaphore::new(self.config.max_workers));

        // Spawn workers
        for doc_ref in to_process {
            let tx = tx.clone();
            let sem = Arc::clone(&sem);
            let source = Arc::clone(&self.source);
            let parser_reg = Arc::clone(&self.parser_registry);
            let pipeline = Arc::clone(&self.pipeline);

            tokio::spawn(async move {
                let _permit = sem.acquire().await.expect("semaphore");
                let result = Self::load_and_chunk(&doc_ref, &*source, &*parser_reg, &*pipeline).await;
                let msg = match result {
                    Ok((chunks, hash)) => WorkerResult::Success { doc_ref, chunks, content_hash: hash },
                    Err(e) => WorkerResult::Failure { doc_ref, error: e.to_string() },
                };
                let _ = tx.send(msg).await;
            });
        }
        drop(tx);

        // Embed loop
        let mut chunk_buffer = Vec::with_capacity(self.config.batch_size);
        let mut processed = 0;
        let mut failed = 0;
        let mut failures = vec![];

        while let Some(msg) = rx.recv().await {
            match msg {
                WorkerResult::Success { doc_ref, chunks, content_hash } => {
                    chunk_buffer.extend(chunks);
                    if chunk_buffer.len() >= self.config.batch_size {
                        self.flush(&mut chunk_buffer).await?;
                    }
                    self.state_store.upsert(&IngestionState {
                        source_id: doc_ref.source_id.clone(),
                        doc_id: doc_ref.doc_id.clone(),
                        content_hash,
                        embedding_model_id: self.config.embedding_model_id.clone(),
                        last_ingested_at: Utc::now(),
                        status: "success".into(),
                        error: None,
                    }).await?;
                    processed += 1;
                }
                WorkerResult::Failure { doc_ref, error } => {
                    self.state_store.upsert(&IngestionState {
                        source_id: doc_ref.source_id.clone(),
                        doc_id: doc_ref.doc_id.clone(),
                        content_hash: String::new(),
                        embedding_model_id: self.config.embedding_model_id.clone(),
                        last_ingested_at: Utc::now(),
                        status: "failed".into(),
                        error: Some(error.clone()),
                    }).await?;
                    failures.push((doc_ref.doc_id, error));
                    failed += 1;
                }
            }
        }

        if !chunk_buffer.is_empty() {
            self.flush(&mut chunk_buffer).await?;
        }

        Ok(BatchJobResult {
            job_id: self.config.job_id.clone(),
            total_seen,
            processed,
            skipped,
            failed,
            duration_seconds: start.elapsed().as_secs_f64(),
            failures,
        })
    }

    async fn partition(&self, refs: &[DocumentRef])
        -> Result<(Vec<DocumentRef>, Vec<DocumentRef>)> {
        let mut to_process = vec![];
        let mut to_skip = vec![];

        for doc_ref in refs {
            if self.config.force_reembed {
                to_process.push(doc_ref.clone());
                continue;
            }
            let state = self.state_store.get(&doc_ref.source_id, &doc_ref.doc_id).await?;
            if state.is_none() {
                to_process.push(doc_ref.clone());
                continue;
            }
            let state = state.unwrap();
            if state.embedding_model_id != self.config.embedding_model_id {
                to_process.push(doc_ref.clone());
                continue;
            }
            let current_hash = self.source.compute_hash(doc_ref).await?;
            if state.content_hash != current_hash {
                to_process.push(doc_ref.clone());
            } else {
                to_skip.push(doc_ref.clone());
            }
        }
        Ok((to_process, to_skip))
    }

    async fn load_and_chunk(
        doc_ref: &DocumentRef,
        source: &dyn SourceConnector,
        parser_reg: &ParserRegistry,
        pipeline: &dyn IngestionPipeline,
    ) -> Result<(Vec<Chunk>, String)> {
        let raw = source.fetch(doc_ref).await?;
        let content_hash = {
            use sha2::{Sha256, Digest};
            format!("{:x}", Sha256::digest(&raw.content))
        };
        let parsed = parser_reg.parse(&raw).await?;
        pipeline.process(&parsed).await?;
        // Chunks are created by pipeline; for batch, return empty vec
        // (actual chunking happens inside pipeline.process)
        Ok((vec![], content_hash))
    }

    async fn flush(&self, buffer: &mut Vec<Chunk>) -> Result<()> {
        if buffer.is_empty() { return Ok(()); }
        // Embedder + vector store calls handled by pipeline
        buffer.clear();
        Ok(())
    }
}
```

---

## Phase 7: Incremental Loader (`src/incremental/`)

### 7.1 — IncrementalLoader struct

```rust
// src/incremental/loader.rs
use std::sync::Arc;
use crate::*;

pub struct IncrementalLoader {
    connector: Arc<dyn SourceConnector>,
    state_store: Arc<dyn StateStore>,
    parser_registry: Arc<ParserRegistry>,
    pipeline: Arc<dyn IngestionPipeline>,
    model_id: String,
}

pub struct LoadResult {
    pub new: u32,
    pub updated: u32,
    pub skipped: u32,
    pub failed: u32,
}

impl IncrementalLoader {
    pub fn new(
        connector: Arc<dyn SourceConnector>,
        state_store: Arc<dyn StateStore>,
        parser_registry: Arc<ParserRegistry>,
        pipeline: Arc<dyn IngestionPipeline>,
        model_id: String,
    ) -> Self {
        Self { connector, state_store, parser_registry, pipeline, model_id }
    }

    pub async fn run(&self, since: Option<DateTime<Utc>>) -> Result<LoadResult> {
        let mut result = LoadResult { new: 0, updated: 0, skipped: 0, failed: 0 };
        let mut stream = self.connector.list_documents(since);

        while let Some(doc_ref) = stream.next().await {
            let doc_ref = doc_ref?;
            match self.process_one(&doc_ref, &mut result).await {
                Ok(()) => {}
                Err(e) => {
                    tracing::error!(source=%doc_ref.source_id, doc=%doc_ref.doc_id, err=%e);
                    self.state_store.upsert(&IngestionState {
                        source_id: doc_ref.source_id.clone(),
                        doc_id: doc_ref.doc_id.clone(),
                        content_hash: String::new(),
                        embedding_model_id: self.model_id.clone(),
                        last_ingested_at: Utc::now(),
                        status: "failed".into(),
                        error: Some(e.to_string()),
                    }).await?;
                    result.failed += 1;
                }
            }
        }
        Ok(result)
    }

    async fn process_one(
        &self,
        doc_ref: &DocumentRef,
        result: &mut LoadResult,
    ) -> Result<()> {
        let state = self.state_store.get(&doc_ref.source_id, &doc_ref.doc_id).await?;
        let current_hash = self.connector.compute_hash(doc_ref).await?;

        if let Some(ref s) = state {
            if s.content_hash == current_hash && s.embedding_model_id == self.model_id {
                result.skipped += 1;
                return Ok(());
            }
        }

        let raw = self.connector.fetch(doc_ref).await?;
        let parsed = self.parser_registry.parse(&raw).await?;
        self.pipeline.process(&parsed).await?;

        let is_new = state.is_none();
        self.state_store.upsert(&IngestionState {
            source_id: doc_ref.source_id.clone(),
            doc_id: doc_ref.doc_id.clone(),
            content_hash: current_hash,
            embedding_model_id: self.model_id.clone(),
            last_ingested_at: Utc::now(),
            status: "success".into(),
            error: None,
        }).await?;

        if is_new { result.new += 1; } else { result.updated += 1; }
        Ok(())
    }
}
```

### 7.2 — SourceRegistry

```rust
// src/incremental/registry.rs
use std::collections::HashMap;
use std::sync::Arc;
use crate::*;

pub struct SourceRegistry {
    connectors: HashMap<String, Arc<dyn SourceConnector>>,
    state_store: Arc<dyn StateStore>,
    parser_registry: Arc<ParserRegistry>,
    pipeline: Arc<dyn IngestionPipeline>,
    model_id: String,
}

impl SourceRegistry {
    pub fn new(
        state_store: Arc<dyn StateStore>,
        parser_registry: Arc<ParserRegistry>,
        pipeline: Arc<dyn IngestionPipeline>,
        model_id: String,
    ) -> Self {
        Self {
            connectors: HashMap::new(),
            state_store,
            parser_registry,
            pipeline,
            model_id,
        }
    }

    pub fn register(&mut self, connector: Arc<dyn SourceConnector>) {
        self.connectors.insert(connector.source_id().to_string(), connector);
    }

    pub async fn run_all(
        &self,
        since: Option<DateTime<Utc>>,
    ) -> HashMap<String, Result<incremental::LoadResult>> {
        let mut results = HashMap::new();
        for (id, connector) in &self.connectors {
            let loader = self.make_loader(Arc::clone(connector));
            results.insert(id.clone(), loader.run(since).await);
        }
        results
    }

    pub async fn run_one(
        &self,
        source_id: &str,
        since: Option<DateTime<Utc>>,
    ) -> Result<incremental::LoadResult> {
        let connector = self.connectors.get(source_id)
            .ok_or_else(|| IngestionError::Source(anyhow::anyhow!("unknown source")))?;
        self.make_loader(Arc::clone(connector)).run(since).await
    }

    pub async fn run_with_cursor(&self, source_id: &str) -> Result<incremental::LoadResult> {
        let since = self.state_store.get_cursor(source_id).await?;
        let run_start = Utc::now();

        let connector = self.connectors.get(source_id)
            .ok_or_else(|| IngestionError::Source(anyhow::anyhow!("unknown source")))?;
        let loader = self.make_loader(Arc::clone(connector));
        let result = loader.run(since).await?;

        if result.failed == 0 {
            self.state_store.set_cursor(source_id, run_start).await?;
        }
        Ok(result)
    }

    pub async fn reconcile(&self, source_id: &str) -> Result<u32> {
        let connector = self.connectors.get(source_id)
            .ok_or_else(|| IngestionError::Source(anyhow::anyhow!("unknown source")))?;

        let live_ids: std::collections::HashSet<String> = {
            let mut stream = connector.list_documents(None);
            let mut ids = std::collections::HashSet::new();
            while let Some(r) = stream.next().await {
                ids.insert(r?.doc_id);
            }
            ids
        };

        let stored = self.state_store.list_by_source(source_id).await?;
        let mut deleted = 0u32;
        for state in stored {
            if !live_ids.contains(&state.doc_id) {
                self.state_store.mark_deleted(source_id, &state.doc_id).await?;
                self.pipeline.delete(&state.doc_id).await?;
                deleted += 1;
            }
        }
        Ok(deleted)
    }

    fn make_loader(&self, connector: Arc<dyn SourceConnector>) -> incremental::IncrementalLoader {
        incremental::IncrementalLoader::new(
            connector,
            Arc::clone(&self.state_store),
            Arc::clone(&self.parser_registry),
            Arc::clone(&self.pipeline),
            self.model_id.clone(),
        )
    }
}
```

---

## Phase 8: Module re-exports (`src/lib.rs`)

```rust
// src/lib.rs
pub mod error;
pub mod types;
pub mod traits;
pub mod config;
pub mod connectors;
pub mod parsers;
pub mod state;
pub mod batch;
pub mod incremental;
pub mod pipeline;
pub mod progress;

// Re-export public API
pub use error::{IngestionError, Result};
pub use types::*;
pub use traits::*;
pub use connectors::LocalFileConnector;
pub use parsers::ParserRegistry;
pub use state::SqliteStateStore;
pub use batch::{BatchLoader, BatchJobConfig, BatchJobResult};
pub use incremental::{IncrementalLoader, SourceRegistry, LoadResult};
```

---

## Phase 9: Testing Strategy

Tests live in `tests/` dir (integration) + `#[cfg(test)]` in source modules (unit).

### 9.1 — Mock implementations (`src/state/mod.rs`, `src/connectors/mod.rs`)

```rust
#[cfg(test)]
pub mod test_mocks {
    use super::*;

    pub struct MockStateStore {
        inner: tokio::sync::Mutex<HashMap<(String, String), IngestionState>>,
    }

    #[async_trait]
    impl StateStore for MockStateStore {
        async fn get(&self, source_id: &str, doc_id: &str)
            -> Result<Option<IngestionState>> {
            Ok(self.inner.lock().await.get(&(source_id.to_string(), doc_id.to_string())).cloned())
        }
        // ... implement others
    }
}
```

### 9.2 — Test cases

```
tests/
  integration_batch.rs
    - dry_run: no state writes
    - fresh load: all docs processed
    - resume: half pre-populated, other half processed
    - force_reembed: all re-processed despite state
    - failure isolation: one error, others succeed

  integration_incremental.rs
    - unchanged doc: skipped
    - hash changed: updated
    - new doc: new count
    - model changed, hash same: re-embed
    - since filter: only recent docs

  integration_both.rs
    - batch loads 100 docs
    - incremental with since=now: 0 found
    - add 5 new files
    - incremental with cursor: finds 5 new
```

---

## Phase 10: CLI / Examples

Optional: `examples/batch.rs`, `examples/incremental.rs` showing usage.

Or integrate into `src/main.rs` if building a CLI binary:

```rust
// src/main.rs (optional)
use clap::{Parser, Subcommand};
use rag_ingestion::*;

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Batch {
        #[arg(long)]
        source_id: String,
        #[arg(long)]
        embedding_model: String,
        #[arg(long)]
        state_db: String,
    },
    Incremental {
        #[arg(long)]
        state_db: String,
        #[arg(long)]
        embedding_model: String,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt().init();
    let cli = Cli::parse();
    // ... wire up loaders per command
    Ok(())
}
```

---

## Implementation Order

| Phase | What | Dependencies |
|---|---|---|
| 0 | Crate structure, `Cargo.toml` | None |
| 1 | `types.rs`, `error.rs` | None |
| 2 | `traits.rs` | types, error |
| 3 | `connectors/`: LocalFile, MockConnector | traits |
| 4 | `state/sqlite.rs`, migrations | traits, types |
| 5 | `parsers/`: registry + Markdown | traits |
| 6 | `batch/loader.rs`, `batch/config.rs` | traits, connectors, parsers, state |
| 7 | `incremental/loader.rs`, `incremental/registry.rs` | traits, connectors, parsers, state |
| 8 | `lib.rs` re-exports | All above |
| 9 | `connectors/confluence.rs` | traits |
| 10 | `parsers/html.rs`, `parsers/pdf.rs` | traits |
| 11 | `tests/` integration | All above |
| 12 | `main.rs` or examples (optional) | All above |

---

## File Structure Summary

```
rag-ingestion/
  Cargo.toml
  src/
    lib.rs
    error.rs
    types.rs
    traits.rs
    config.rs
    connectors/
      mod.rs
      local_file.rs
      confluence.rs
    parsers/
      mod.rs
      markdown.rs
      html.rs
      pdf.rs
    state/
      mod.rs
      sqlite.rs
    batch/
      mod.rs
      loader.rs
      config.rs
    incremental/
      mod.rs
      loader.rs
      registry.rs
    pipeline/
      mod.rs
    progress.rs
    main.rs (optional)
  migrations/
    0001_init.sql
  tests/
    fixtures/
      sample.md
      sample_manifest.json
    integration_batch.rs
    integration_incremental.rs
    integration_both.rs
    common/
      mod.rs (shared test helpers)
```

---

## Key Design Decisions

1. **Single crate, not workspace**: Shared traits, state, connectors, parsers. Both loaders live in `batch/` and `incremental/` modules.

2. **Batch ≠ Incremental, both ≠ SourceConnector**: 
   - Connectors (LocalFile, Confluence) handle listing + fetching, agnostic to batch vs incremental
   - Batch launches workers in parallel, embeds in batches, force_reembed for model swaps
   - Incremental processes serially per doc, uses cursors for efficiency, reconciles stale docs

3. **Arc<dyn Trait> for registries**: Both loaders and registry hold connectors as `Arc<dyn SourceConnector>`, enabling mixed types in one map.

4. **StateStore unifies dedup + cursors**: Single SQLite file, same pool, avoids cross-file transaction issues.

5. **IngestionPipeline abstraction**: Chunk → Embed → Upsert. Both batch and incremental call the same pipeline. Chunker/Embedder/VectorStore are pluggable behind one trait.

6. **Traits drive composition**: Add new connector? Implement `SourceConnector`. Add new parser? Implement `DocumentParser`. No coupling.
