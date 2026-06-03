# Rust Batch Loading Implementation Plan

Translated from `architecture/batch-loading.md`. Preserves all semantic behavior;
adapts Python threading model to tokio async + mpsc channels.

---

## Phase 1 — Core Data Structures & Trait Definitions

### 1.1 Cargo.toml dependencies

```toml
[dependencies]
tokio          = { version = "1", features = ["full"] }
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
async-trait    = "0.1"
```

### 1.2 Error strategy

Use `thiserror` for domain errors, `anyhow` at call sites.
A single `BatchError` enum covers all failure modes; callers use `anyhow::Result`.

```rust
// src/error.rs
use thiserror::Error;

#[derive(Debug, Error)]
pub enum BatchError {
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
}
```

### 1.3 Core value types

```rust
// src/types.rs
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentRef {
    pub source_id: String,
    pub doc_id: String,
    pub title: String,
    pub last_modified: DateTime<Utc>,
    pub metadata: HashMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawDocument {
    pub doc_ref: DocumentRef,
    pub content: Vec<u8>,
    pub content_type: String,   // "application/pdf", "text/markdown", etc.
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedDocument {
    pub doc_ref: DocumentRef,
    pub text: String,
    pub sections: Vec<Section>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Section {
    pub heading: Option<String>,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    pub chunk_id: String,       // "{doc_id}::chunk::{n}"
    pub doc_id: String,
    pub source_id: String,
    pub text: String,
    pub metadata: HashMap<String, serde_json::Value>,
}

pub type Embedding = Vec<f32>;
```

### 1.4 Primary traits

Use `async-trait` for all async trait methods. Prefer `Arc<dyn Trait>` for storage in structs (avoids lifetime tangles with `Box<dyn Trait>`). Use generics only when monomorphization matters for hot paths (chunker/embedder).

```rust
// src/traits.rs
use async_trait::async_trait;
use crate::{error::BatchError, types::*};

/// Produces a finite enumerable stream of document references.
/// Sync because listing is cheap I/O (directory walk, JSON parse).
pub trait BatchSource: Send + Sync {
    fn list_documents(&self) -> anyhow::Result<Vec<DocumentRef>>;
    fn total_count(&self) -> Option<usize>;
}

/// Fetches raw bytes for a document reference.
#[async_trait]
pub trait SourceConnector: Send + Sync {
    async fn fetch(&self, doc_ref: &DocumentRef) -> Result<RawDocument, BatchError>;
    /// Cheap content hash — may read file metadata or use stored ETag.
    async fn compute_hash(&self, doc_ref: &DocumentRef) -> anyhow::Result<String>;
}

/// Converts raw bytes to structured text.
pub trait Parser: Send + Sync {
    fn content_types(&self) -> &[&str];
    fn parse(&self, raw: &RawDocument) -> anyhow::Result<ParsedDocument>;
}

/// Splits a parsed document into chunks.
pub trait Chunker: Send + Sync {
    fn chunk(&self, doc: &ParsedDocument) -> anyhow::Result<Vec<Chunk>>;
}

/// Embeds a batch of text strings. Called serially; GPU batching is internal.
#[async_trait]
pub trait Embedder: Send + Sync {
    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Embedding>, BatchError>;
    fn model_id(&self) -> &str;
}

/// Upserts chunk+embedding pairs into the vector store.
#[async_trait]
pub trait VectorStore: Send + Sync {
    async fn upsert_batch(
        &self,
        items: &[(Chunk, Embedding)],
    ) -> Result<(), BatchError>;
}

/// Deduplication + resumability state backend.
#[async_trait]
pub trait StateStore: Send + Sync {
    async fn get(
        &self,
        source_id: &str,
        doc_id: &str,
    ) -> anyhow::Result<Option<IngestionState>>;

    async fn upsert(&self, state: IngestionState) -> anyhow::Result<()>;
}
```

### 1.5 Job config & result

```rust
// src/config.rs
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchJobConfig {
    pub job_id: String,
    pub source_id: String,
    pub embedding_model_id: String,
    pub force_reembed: bool,
    pub batch_size: usize,      // chunks per embed call
    pub max_workers: usize,     // parallel fetch+parse+chunk tasks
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchJobResult {
    pub job_id: String,
    pub total_seen: usize,
    pub processed: usize,
    pub skipped: usize,
    pub failed: usize,
    pub duration_seconds: f64,
    pub failures: Vec<(String, String)>,  // (doc_id, error_message)
}
```

---

## Phase 2 — Source Implementations

### 2.1 DirectoryBatchSource

Uses `walkdir` for recursive traversal. `total_count` does a second walk — acceptable since it runs once before processing starts.

```rust
// src/sources/directory.rs
use std::path::PathBuf;
use walkdir::WalkDir;
use crate::{traits::BatchSource, types::DocumentRef};

pub struct DirectoryBatchSource {
    pub directory: PathBuf,
    pub extensions: Vec<String>,    // [".pdf", ".md"]
    pub source_id: String,
}

impl BatchSource for DirectoryBatchSource {
    fn list_documents(&self) -> anyhow::Result<Vec<DocumentRef>> {
        let mut refs = Vec::new();
        let mut entries: Vec<_> = WalkDir::new(&self.directory)
            .into_iter()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().is_file())
            .filter(|e| {
                e.path()
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .map(|ext| self.extensions.iter().any(|x| x.trim_start_matches('.') == ext))
                    .unwrap_or(false)
            })
            .collect();
        entries.sort_by_key(|e| e.path().to_owned());

        for entry in entries {
            let path = entry.path();
            let rel = path.strip_prefix(&self.directory)?.to_string_lossy().to_string();
            let mtime = entry.metadata()?.modified()?;
            let last_modified = chrono::DateTime::<chrono::Utc>::from(mtime);

            refs.push(DocumentRef {
                source_id: self.source_id.clone(),
                doc_id: rel.clone(),
                title: path.file_stem().and_then(|s| s.to_str()).unwrap_or(&rel).to_string(),
                last_modified,
                metadata: [("absolute_path".to_string(),
                    serde_json::Value::String(path.to_string_lossy().to_string()))]
                    .into_iter().collect(),
            });
        }
        Ok(refs)
    }

    fn total_count(&self) -> Option<usize> {
        Some(
            WalkDir::new(&self.directory)
                .into_iter()
                .filter_map(|e| e.ok())
                .filter(|e| e.file_type().is_file())
                .filter(|e| {
                    e.path()
                        .extension()
                        .and_then(|ext| ext.to_str())
                        .map(|ext| self.extensions.iter().any(|x| x.trim_start_matches('.') == ext))
                        .unwrap_or(false)
                })
                .count(),
        )
    }
}
```

### 2.2 ManifestBatchSource

```rust
// src/sources/manifest.rs
use std::path::PathBuf;
use serde::Deserialize;
use crate::{traits::BatchSource, types::DocumentRef};

#[derive(Deserialize)]
struct ManifestEntry {
    path: String,
    id: Option<String>,
    title: Option<String>,
    metadata: Option<std::collections::HashMap<String, serde_json::Value>>,
}

pub struct ManifestBatchSource {
    pub source_id: String,
    entries: Vec<ManifestEntry>,
}

impl ManifestBatchSource {
    pub fn from_file(manifest_path: &PathBuf, source_id: String) -> anyhow::Result<Self> {
        let data = std::fs::read_to_string(manifest_path)?;
        let entries: Vec<ManifestEntry> = serde_json::from_str(&data)?;
        Ok(Self { source_id, entries })
    }
}

impl BatchSource for ManifestBatchSource {
    fn list_documents(&self) -> anyhow::Result<Vec<DocumentRef>> {
        self.entries.iter().map(|e| {
            let path = PathBuf::from(&e.path);
            let mtime = std::fs::metadata(&path)?.modified()?;
            let last_modified = chrono::DateTime::<chrono::Utc>::from(mtime);
            let doc_id = e.id.clone().unwrap_or_else(|| e.path.clone());
            let title = e.title.clone()
                .unwrap_or_else(|| path.file_stem().and_then(|s| s.to_str()).unwrap_or(&doc_id).to_string());
            Ok(DocumentRef {
                source_id: self.source_id.clone(),
                doc_id,
                title,
                last_modified,
                metadata: e.metadata.clone().unwrap_or_default(),
            })
        }).collect()
    }

    fn total_count(&self) -> Option<usize> { Some(self.entries.len()) }
}
```

### 2.3 SourceConnectorBatchSource adapter

Wraps any `SourceConnector` that can enumerate all documents (no `since` cursor). The `list_documents` call is blocking in trait signature, so spawn it inside a `tokio::runtime::Handle::block_on` or provide an async version.

Preferred approach: add a second async trait `AsyncBatchSource` and blanket-impl `BatchSource` for sources where `list_all` is cheap enough to block. For remote connectors, provide `AsyncBatchSource::list_documents_async` and call it with `block_in_place` during the partition step.

```rust
// src/sources/connector_adapter.rs
use std::sync::Arc;
use crate::{traits::{BatchSource, SourceConnector}, types::DocumentRef};

pub struct SourceConnectorBatchSource {
    connector: Arc<dyn SourceConnector>,
    runtime: tokio::runtime::Handle,
}

impl SourceConnectorBatchSource {
    pub fn new(connector: Arc<dyn SourceConnector>) -> Self {
        Self { connector, runtime: tokio::runtime::Handle::current() }
    }
}

impl BatchSource for SourceConnectorBatchSource {
    fn list_documents(&self) -> anyhow::Result<Vec<DocumentRef>> {
        // Block the sync trait call against the async connector.
        self.runtime.block_on(self.connector.list_all())
            .map_err(|e| anyhow::anyhow!(e))
    }

    fn total_count(&self) -> Option<usize> { None }
}
```

Add `list_all(&self) -> anyhow::Result<Vec<DocumentRef>>` to `SourceConnector` as a default method that calls `list_documents(since=None)` internally.

---

## Phase 3 — BatchLoader Main Loop

### 3.1 Concurrency model

```
                  ┌─────────────────────────┐
list_documents()  │  partition (sync, main)  │
                  └──────────┬──────────────┘
                             │ to_process Vec<DocumentRef>
                             ▼
              ┌──────────────────────────────┐
              │  tokio::spawn × max_workers  │  fetch + parse + chunk
              │  (semaphore-bounded)         │
              └──────────┬───────────────────┘
                         │ tx.send(WorkerResult)
                         ▼
              ┌──────────────────────────────┐
              │  embed loop (main task)      │  accumulate chunk_buffer
              │  flush at batch_size         │  embed → vector store
              └──────────────────────────────┘
```

Use `tokio::sync::Semaphore` to bound parallelism rather than a fixed thread pool. Use `tokio::sync::mpsc` channel for worker → embedder handoff.

### 3.2 Worker result type

```rust
// src/loader.rs (types)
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
```

### 3.3 BatchLoader struct

```rust
use std::sync::Arc;
use tokio::sync::{mpsc, Semaphore};
use crate::{
    config::{BatchJobConfig, BatchJobResult},
    error::BatchError,
    traits::*,
    types::*,
};

pub struct BatchLoader {
    source: Arc<dyn BatchSource>,
    connector: Arc<dyn SourceConnector>,
    parser_registry: Arc<ParserRegistry>,
    chunker: Arc<dyn Chunker>,
    embedder: Arc<dyn Embedder>,
    vector_store: Arc<dyn VectorStore>,
    state_store: Arc<dyn StateStore>,
    config: BatchJobConfig,
}
```

All dependencies are `Arc<dyn Trait>` — no lifetime parameters on `BatchLoader` itself. This lets `BatchLoader` itself be `Send + Sync` and moved into async tasks.

### 3.4 Main `run` method

```rust
impl BatchLoader {
    pub async fn run(&self) -> anyhow::Result<BatchJobResult> {
        let start = std::time::Instant::now();

        let refs = self.source.list_documents()?;
        let total_seen = refs.len();

        let (to_process, to_skip) = self.partition(&refs).await?;
        let skipped = to_skip.len();

        if self.config.dry_run {
            tracing::info!(
                job_id = %self.config.job_id,
                "[dry-run] Would process {}, skip {}",
                to_process.len(), skipped
            );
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

        // Spawn all workers
        for doc_ref in to_process {
            let tx = tx.clone();
            let sem = sem.clone();
            let connector = self.connector.clone();
            let parser_registry = self.parser_registry.clone();
            let chunker = self.chunker.clone();

            tokio::spawn(async move {
                let _permit = sem.acquire().await.expect("semaphore closed");
                let result = Self::load_and_chunk(doc_ref.clone(), &*connector, &*parser_registry, &*chunker).await;
                let msg = match result {
                    Ok((chunks, content_hash)) => WorkerResult::Success { doc_ref, chunks, content_hash },
                    Err(e) => WorkerResult::Failure { doc_ref, error: e.to_string() },
                };
                let _ = tx.send(msg).await;
            });
        }
        drop(tx); // close sender side so rx drains when all workers done

        // Embed loop — runs on main task, serially
        let mut chunk_buffer: Vec<Chunk> = Vec::with_capacity(self.config.batch_size);
        let mut processed = 0usize;
        let mut failed = 0usize;
        let mut failures: Vec<(String, String)> = vec![];

        while let Some(msg) = rx.recv().await {
            match msg {
                WorkerResult::Success { doc_ref, chunks, content_hash } => {
                    chunk_buffer.extend(chunks);
                    if chunk_buffer.len() >= self.config.batch_size {
                        self.flush(&mut chunk_buffer).await?;
                    }
                    self.state_store.upsert(IngestionState {
                        source_id: doc_ref.source_id.clone(),
                        doc_id: doc_ref.doc_id.clone(),
                        content_hash,
                        embedding_model_id: self.config.embedding_model_id.clone(),
                        last_ingested_at: chrono::Utc::now(),
                        status: "success".to_string(),
                        error: None,
                    }).await?;
                    processed += 1;
                }
                WorkerResult::Failure { doc_ref, error } => {
                    self.state_store.upsert(IngestionState {
                        source_id: doc_ref.source_id.clone(),
                        doc_id: doc_ref.doc_id.clone(),
                        content_hash: String::new(),
                        embedding_model_id: self.config.embedding_model_id.clone(),
                        last_ingested_at: chrono::Utc::now(),
                        status: "failed".to_string(),
                        error: Some(error.clone()),
                    }).await?;
                    failures.push((doc_ref.doc_id, error));
                    failed += 1;
                }
            }
        }

        // Flush remainder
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
}
```

### 3.5 Helper methods

```rust
impl BatchLoader {
    async fn partition(
        &self,
        refs: &[DocumentRef],
    ) -> anyhow::Result<(Vec<DocumentRef>, Vec<DocumentRef>)> {
        let mut to_process = vec![];
        let mut to_skip = vec![];

        for doc_ref in refs {
            if self.config.force_reembed {
                to_process.push(doc_ref.clone());
                continue;
            }
            let state = self.state_store.get(&doc_ref.source_id, &doc_ref.doc_id).await?;
            match state {
                None => to_process.push(doc_ref.clone()),
                Some(s) if s.embedding_model_id != self.config.embedding_model_id => {
                    to_process.push(doc_ref.clone());
                }
                Some(s) => {
                    let current_hash = self.connector.compute_hash(doc_ref).await?;
                    if s.content_hash != current_hash {
                        to_process.push(doc_ref.clone());
                    } else {
                        to_skip.push(doc_ref.clone());
                    }
                }
            }
        }
        Ok((to_process, to_skip))
    }

    async fn load_and_chunk(
        doc_ref: DocumentRef,
        connector: &dyn SourceConnector,
        parser_registry: &ParserRegistry,
        chunker: &dyn Chunker,
    ) -> Result<(Vec<Chunk>, String), BatchError> {
        let raw = connector.fetch(&doc_ref).await?;
        let content_hash = {
            use sha2::{Sha256, Digest};
            format!("{:x}", Sha256::digest(&raw.content))
        };
        let parsed = parser_registry
            .parse(&raw)
            .map_err(|e| BatchError::Parse { doc_id: doc_ref.doc_id.clone(), source: e })?;
        let chunks = chunker
            .chunk(&parsed)
            .map_err(|e| BatchError::Chunk { doc_id: doc_ref.doc_id.clone(), source: e })?;
        Ok((chunks, content_hash))
    }

    async fn flush(&self, buffer: &mut Vec<Chunk>) -> Result<(), BatchError> {
        if buffer.is_empty() { return Ok(()); }
        let texts: Vec<String> = buffer.iter().map(|c| c.text.clone()).collect();
        let embeddings = self.embedder.embed_batch(&texts).await?;
        let pairs: Vec<(Chunk, Embedding)> = buffer.drain(..).zip(embeddings).collect();
        self.vector_store.upsert_batch(&pairs).await?;
        Ok(())
    }
}
```

**Note on `load_and_chunk` being a free-ish function:** it takes plain trait-object references instead of `&self` so it can be moved cleanly into `tokio::spawn` without cloning `self`. The `Arc` clones happen at the call site before spawn.

---

## Phase 4 — State Management (StateStore)

### 4.1 IngestionState type

```rust
// src/state.rs
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, sqlx::FromRow)]
pub struct IngestionState {
    pub source_id: String,
    pub doc_id: String,
    pub content_hash: String,
    pub embedding_model_id: String,
    pub last_ingested_at: DateTime<Utc>,
    pub status: String,            // "success" | "failed"
    pub error: Option<String>,
}
```

### 4.2 SQLite implementation with sqlx

Use `sqlx` (async, compile-time checked queries). Store in a single `ingestion_state` table. Primary key is `(source_id, doc_id)` — single row per document, updated on each run.

```rust
// src/state/sqlite.rs
use sqlx::{SqlitePool, sqlite::SqliteConnectOptions};
use crate::{state::IngestionState, traits::StateStore};

pub struct SqliteStateStore {
    pool: SqlitePool,
}

impl SqliteStateStore {
    pub async fn new(db_path: &str) -> anyhow::Result<Self> {
        let opts = SqliteConnectOptions::new()
            .filename(db_path)
            .create_if_missing(true);
        let pool = SqlitePool::connect_with(opts).await?;
        sqlx::migrate!("./migrations").run(&pool).await?;
        Ok(Self { pool })
    }
}

#[async_trait::async_trait]
impl StateStore for SqliteStateStore {
    async fn get(&self, source_id: &str, doc_id: &str) -> anyhow::Result<Option<IngestionState>> {
        let row = sqlx::query_as::<_, IngestionState>(
            "SELECT * FROM ingestion_state WHERE source_id = ? AND doc_id = ?"
        )
        .bind(source_id)
        .bind(doc_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row)
    }

    async fn upsert(&self, state: IngestionState) -> anyhow::Result<()> {
        sqlx::query(
            "INSERT INTO ingestion_state
             (source_id, doc_id, content_hash, embedding_model_id, last_ingested_at, status, error)
             VALUES (?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(source_id, doc_id)
             DO UPDATE SET
               content_hash = excluded.content_hash,
               embedding_model_id = excluded.embedding_model_id,
               last_ingested_at = excluded.last_ingested_at,
               status = excluded.status,
               error = excluded.error"
        )
        .bind(&state.source_id)
        .bind(&state.doc_id)
        .bind(&state.content_hash)
        .bind(&state.embedding_model_id)
        .bind(state.last_ingested_at)
        .bind(&state.status)
        .bind(&state.error)
        .execute(&self.pool)
        .await?;
        Ok(())
    }
}
```

### 4.3 Migration file

```sql
-- migrations/0001_init.sql
CREATE TABLE IF NOT EXISTS ingestion_state (
    source_id           TEXT NOT NULL,
    doc_id              TEXT NOT NULL,
    content_hash        TEXT NOT NULL,
    embedding_model_id  TEXT NOT NULL,
    last_ingested_at    TEXT NOT NULL,
    status              TEXT NOT NULL,
    error               TEXT,
    PRIMARY KEY (source_id, doc_id)
);
CREATE INDEX IF NOT EXISTS idx_state_model ON ingestion_state(embedding_model_id);
```

### 4.4 Dedup key design

The Python design uses `(content_hash, embedding_model_id)` as the dedup key. In the Rust implementation this is enforced in `partition()`: a document is re-processed if either the hash or the model ID differs from what's stored. The SQLite PK is `(source_id, doc_id)` — one row per document regardless of model, so model swaps overwrite the model_id field in-place and don't accumulate rows.

---

## Phase 5 — Observability & Logging

### 5.1 Structured logging with `tracing`

Initialize in `main`:

```rust
tracing_subscriber::fmt()
    .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
    .init();
```

Add spans at key boundaries:

```rust
#[tracing::instrument(skip(connector, parser_registry, chunker), fields(doc_id = %doc_ref.doc_id))]
async fn load_and_chunk(...) { ... }
```

Log at INFO: partition counts, flush events, final result.
Log at DEBUG: per-document state decisions.
Log at WARN: per-document failures.

### 5.2 Progress bars with `indicatif`

```rust
// src/progress.rs
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};

pub struct BatchProgress {
    pub multi: MultiProgress,
    pub overall: ProgressBar,
    pub embed: ProgressBar,
}

impl BatchProgress {
    pub fn new(total: usize) -> Self {
        let multi = MultiProgress::new();
        let style = ProgressStyle::with_template(
            "[{elapsed_precise}] {bar:40.cyan/blue} {pos}/{len} {msg}"
        ).unwrap();
        let overall = multi.add(ProgressBar::new(total as u64));
        overall.set_style(style.clone());
        overall.set_message("docs");
        let embed = multi.add(ProgressBar::new_spinner());
        embed.set_message("embedding...");
        Self { multi, overall, embed }
    }
}
```

Increment `overall` after each `WorkerResult` received in the embed loop. Use `embed.set_message(format!("embedding batch {}", n))` on each flush.

### 5.3 Final summary

Print `BatchJobResult` fields as a structured table using `tracing::info!` or direct `eprintln!` for CLI output. Include:
- Total seen / processed / skipped / failed
- Duration and throughput (docs/sec, chunks/sec)
- List of failed doc IDs with truncated error

---

## Phase 6 — Testing Strategy

### 6.1 In-memory mock implementations

Define test mocks in a `tests/common/` module or behind `#[cfg(test)]`.

```rust
// tests/common/mocks.rs

pub struct MockStateStore {
    inner: tokio::sync::Mutex<std::collections::HashMap<(String, String), IngestionState>>,
}
impl MockStateStore {
    pub fn new() -> Self { Self { inner: Default::default() } }
}
#[async_trait::async_trait]
impl StateStore for MockStateStore {
    async fn get(&self, source_id: &str, doc_id: &str) -> anyhow::Result<Option<IngestionState>> {
        Ok(self.inner.lock().await.get(&(source_id.to_string(), doc_id.to_string())).cloned())
    }
    async fn upsert(&self, state: IngestionState) -> anyhow::Result<()> {
        self.inner.lock().await.insert((state.source_id.clone(), state.doc_id.clone()), state);
        Ok(())
    }
}

pub struct MockEmbedder;
#[async_trait::async_trait]
impl Embedder for MockEmbedder {
    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Embedding>, BatchError> {
        Ok(texts.iter().map(|_| vec![0.0f32; 384]).collect())
    }
    fn model_id(&self) -> &str { "mock-v1" }
}

pub struct MockVectorStore {
    pub upserted: tokio::sync::Mutex<Vec<(Chunk, Embedding)>>,
}
#[async_trait::async_trait]
impl VectorStore for MockVectorStore {
    async fn upsert_batch(&self, items: &[(Chunk, Embedding)]) -> Result<(), BatchError> {
        self.upserted.lock().await.extend_from_slice(items);
        Ok(())
    }
}
```

### 6.2 Test fixtures

```
tests/
  fixtures/
    docs/
      sample.md
      sample.pdf
    manifests/
      valid.json
      missing_file.json
  common/
    mocks.rs
    mod.rs
```

### 6.3 Test cases

**Unit tests** (in `src/` with `#[cfg(test)]`):
- `DirectoryBatchSource::list_documents` returns sorted refs, filters extensions
- `ManifestBatchSource::from_file` returns correct doc count, handles missing files gracefully
- `partition` correctly separates to_process vs to_skip given mocked state
- `flush` calls embedder and vector store with correct sizes
- `load_and_chunk` produces correct content hash (deterministic input → deterministic SHA256)

**Integration tests** (`tests/*.rs`):
- Full `BatchLoader::run` with `dry_run=true` — no state writes, no embedder calls
- Full run with empty state store — all docs processed, all written to mock vector store
- Resume: pre-populate state store with half the docs, verify only other half processed
- `force_reembed=True` — all docs processed despite state store being fully populated
- Failure isolation: one connector fetch returns error — failed count increments, others succeed
- Model swap: state has `model_id=v1`, config has `model_id=v2` — all re-processed

**Test runner:**
```bash
cargo test                   # all tests
cargo test -- --nocapture    # with stdout (see tracing output)
RUST_LOG=debug cargo test    # with debug tracing
```

---

## File Layout

```
src/
  lib.rs
  error.rs
  types.rs
  config.rs
  traits.rs
  loader.rs          # BatchLoader
  sources/
    mod.rs
    directory.rs
    manifest.rs
    connector_adapter.rs
  state/
    mod.rs
    sqlite.rs
  progress.rs
  parser_registry.rs
  main.rs            # CLI entrypoint (clap)
migrations/
  0001_init.sql
tests/
  fixtures/
  common/
    mocks.rs
    mod.rs
  batch_loader_integration.rs
  sources_unit.rs
  state_unit.rs
```

---

## Implementation Order

1. `error.rs`, `types.rs`, `config.rs` — zero deps, compile immediately
2. `traits.rs` — all trait definitions; everything else depends on these
3. `state/sqlite.rs` + migration — can be tested standalone
4. `sources/directory.rs`, `sources/manifest.rs` — no async, easy to unit test
5. `loader.rs` — `partition`, `load_and_chunk`, `flush`, then `run`
6. `sources/connector_adapter.rs` — needs loader pattern established first
7. `progress.rs` — add after run loop works; purely additive
8. `main.rs` (clap CLI) — wire everything together last

Each phase builds on compiled previous phases. Mocks enable testing phases 4–6 before real connector/embedder/vector store implementations exist.
