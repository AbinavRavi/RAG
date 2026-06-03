# Rust Incremental Loading — Implementation Plan

Translated from `architecture/incremental-loading.md`. Preserves polling-based dedup via content hash;
adapts Python traits + registries to Rust `Arc<dyn Trait>`, async streams, and SQLite.

---

## Phase 0: Workspace Setup

Create a Cargo workspace with these crates:

```
rag-ingestion/
  Cargo.toml          # workspace
  crates/
    rag-types/        # shared types (no I/O)
    rag-state/        # StateStore trait + SQLite impl
    rag-connectors/   # SourceConnector impls
    rag-parsers/      # ParserRegistry + parsers
    rag-pipeline/     # IncrementalLoader + SourceRegistry
    rag-cli/          # binary entry point
```

Shared deps: `tokio`, `async-trait`, `chrono`, `sha2`, `serde`, `sqlx` (SQLite), `anyhow`, `thiserror`, `bytes`, `async-stream`, `futures`.

---

## Phase 1: Core Types (`rag-types`)

### 1.1 — `DocumentRef`

```rust
use chrono::{DateTime, Utc};
use std::collections::HashMap;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DocumentRef {
    pub source_id: String,
    pub doc_id: String,
    pub title: String,
    pub last_modified: DateTime<Utc>,
    pub metadata: HashMap<String, serde_json::Value>,
}
```

### 1.2 — `RawDocument`

```rust
#[derive(Debug)]
pub struct RawDocument {
    pub doc_ref: DocumentRef,
    pub content: bytes::Bytes,
    pub content_type: String,   // "application/pdf", "text/markdown", "text/html"
}
```

Use `bytes::Bytes` (zero-copy ref-counted buffer). Connectors produce it; parsers consume a slice.

### 1.3 — `IngestionState`

```rust
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct IngestionState {
    pub source_id: String,
    pub doc_id: String,
    pub content_hash: String,
    pub embedding_model_id: String,
    pub last_ingested_at: DateTime<Utc>,
    pub status: IngestionStatus,
    pub error: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, sqlx::Type)]
#[sqlx(type_name = "TEXT")]
pub enum IngestionStatus { Success, Failed, Pending }
```

### 1.4 — `LoadResult` & `IngestionError`

```rust
#[derive(Debug, Default)]
pub struct LoadResult {
    pub new: u32,
    pub updated: u32,
    pub skipped: u32,
    pub failed: u32,
}

#[derive(Debug, thiserror::Error)]
pub enum IngestionError {
    #[error("connector error: {0}")]    Connector(#[from] anyhow::Error),
    #[error("unsupported type: {0}")]  UnsupportedType(String),
    #[error("state store: {0}")]       State(#[from] sqlx::Error),
}
```

---

## Phase 2: `SourceConnector` Trait (`rag-types` or `rag-connectors`)

### 2.1 — Why `async-trait`

`fetch` does network/disk I/O. `list_documents` paginates. Both must be `async`. Rust traits don't support `async fn` in object-safe position without `async-trait` (pre-RPITIT stable) or the nightly `async fn in trait` feature. Use `async-trait` crate for now; migrate to RPITIT when stable.

```rust
use async_trait::async_trait;
use futures::stream::BoxStream;

#[async_trait]
pub trait SourceConnector: Send + Sync {
    fn source_id(&self) -> &str;

    /// Stream refs, optionally filtered by modification time.
    /// Returns a pinned boxed stream so connectors can paginate lazily.
    fn list_documents<'a>(
        &'a self,
        since: Option<DateTime<Utc>>,
    ) -> BoxStream<'a, Result<DocumentRef, IngestionError>>;

    /// Fetch full content. Always async — may hit network.
    async fn fetch(&self, doc_ref: &DocumentRef) -> Result<RawDocument, IngestionError>;

    /// Cheap change signal. Default: fetch + SHA-256. Override for efficiency.
    async fn compute_hash(&self, doc_ref: &DocumentRef) -> Result<String, IngestionError> {
        let doc = self.fetch(doc_ref).await?;
        Ok(sha256_hex(&doc.content))
    }
}
```

Key decisions:
- `BoxStream<'a, Result<DocumentRef, IngestionError>>` — lazy, backpressure-friendly, works with `tokio::select!` later
- `&self` (not `&mut self`) — connectors are stateless; share via `Arc`
- `Send + Sync` bounds required for `Arc<dyn SourceConnector>` in registry

### 2.2 — Helper

```rust
fn sha256_hex(data: &[u8]) -> String {
    use sha2::{Sha256, Digest};
    format!("{:x}", Sha256::digest(data))
}
```

---

## Phase 3: `StateStore` Trait + SQLite Impl (`rag-state`)

### 3.1 — Trait

```rust
#[async_trait]
pub trait StateStore: Send + Sync {
    async fn get(&self, source_id: &str, doc_id: &str) -> Result<Option<IngestionState>, IngestionError>;
    async fn upsert(&self, state: &IngestionState) -> Result<(), IngestionError>;
    async fn mark_deleted(&self, source_id: &str, doc_id: &str) -> Result<(), IngestionError>;
    async fn list_by_source(&self, source_id: &str) -> Result<Vec<IngestionState>, IngestionError>;

    // Phase 2: cursor support
    async fn get_cursor(&self, source_id: &str) -> Result<Option<DateTime<Utc>>, IngestionError>;
    async fn set_cursor(&self, source_id: &str, cursor: DateTime<Utc>) -> Result<(), IngestionError>;
}
```

Cursor operations live on `StateStore` directly (not a separate store). Rationale: SQLite is single-file; adding two columns to an existing `source_cursors` table avoids a second db file with cross-file transaction issues.

### 3.2 — SQLite Schema

```sql
CREATE TABLE IF NOT EXISTS ingestion_state (
    source_id          TEXT NOT NULL,
    doc_id             TEXT NOT NULL,
    content_hash       TEXT NOT NULL,
    embedding_model_id TEXT NOT NULL,
    last_ingested_at   TEXT NOT NULL,   -- ISO8601
    status             TEXT NOT NULL,
    error              TEXT,
    PRIMARY KEY (source_id, doc_id)
);

CREATE TABLE IF NOT EXISTS source_cursors (
    source_id   TEXT PRIMARY KEY,
    cursor_at   TEXT NOT NULL            -- ISO8601, updated after successful run
);
```

### 3.3 — `SqliteStateStore`

```rust
pub struct SqliteStateStore {
    pool: sqlx::SqlitePool,  // Arc internally; cheap to clone
}

impl SqliteStateStore {
    pub async fn new(path: &str) -> Result<Self, sqlx::Error> {
        let pool = SqlitePool::connect(&format!("sqlite:{path}?mode=rwc")).await?;
        sqlx::migrate!("./migrations").run(&pool).await?;
        Ok(Self { pool })
    }
}
```

Use `sqlx::migrate!` with embedded migrations. `sqlx::query_as!` macro for compile-time query checking.

---

## Phase 4: Local File Connector (`rag-connectors`)

### 4.1 — Struct

```rust
pub struct LocalFileConnector {
    directory: PathBuf,
    extensions: Vec<String>,   // [".pdf", ".md"]
    source_id_str: String,
}
```

### 4.2 — `list_documents` with `since`

```rust
fn list_documents<'a>(
    &'a self,
    since: Option<DateTime<Utc>>,
) -> BoxStream<'a, Result<DocumentRef, IngestionError>> {
    let stream = async_stream::try_stream! {
        let mut walker = walkdir::WalkDir::new(&self.directory)
            .follow_links(false)
            .into_iter();

        for entry in walker.filter_map(|e| e.ok()) {
            let path = entry.path();
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if !self.extensions.iter().any(|e| e.trim_start_matches('.') == ext) {
                continue;
            }
            let meta = tokio::fs::metadata(path).await?;
            let mtime: DateTime<Utc> = meta.modified()?.into();
            if let Some(since) = since {
                if mtime <= since { continue; }  // <=, not <; same-second edits pass
            }
            yield DocumentRef {
                source_id: self.source_id_str.clone(),
                doc_id: path.strip_prefix(&self.directory)
                    .unwrap().to_string_lossy().into_owned(),
                title: path.file_stem().unwrap_or_default()
                    .to_string_lossy().into_owned(),
                last_modified: mtime,
                metadata: [("absolute_path".into(),
                    serde_json::Value::String(path.to_string_lossy().into_owned()))]
                    .into(),
            };
        }
    };
    Box::pin(stream)
}
```

Use `async-stream` crate for the `try_stream!` macro — it turns imperative loops into `Stream`. `walkdir` is sync; `tokio::fs::metadata` is async. For large trees consider `tokio::task::spawn_blocking(|| walkdir::WalkDir...)`.

### 4.3 — `fetch`

```rust
async fn fetch(&self, doc_ref: &DocumentRef) -> Result<RawDocument, IngestionError> {
    let path = self.directory.join(&doc_ref.doc_id);
    let content = tokio::fs::read(&path).await
        .map_err(|e| IngestionError::Connector(e.into()))?;
    let content_type = match path.extension().and_then(|e| e.to_str()) {
        Some("pdf") => "application/pdf",
        Some("md") | Some("mdx") => "text/markdown",
        _ => "application/octet-stream",
    }.to_string();
    Ok(RawDocument { doc_ref: doc_ref.clone(), content: content.into(), content_type })
}
// compute_hash: uses default (fetch + sha256). Correct for local files.
```

---

## Phase 5: Confluence Connector (`rag-connectors`)

### 5.1 — Struct

```rust
pub struct ConfluenceConnector {
    client: reqwest::Client,
    base_url: String,
    space_key: String,
    source_id_str: String,
}
```

`reqwest::Client` is `Arc`-wrapped internally — clone freely.

### 5.2 — `list_documents` with CQL + pagination

```rust
fn list_documents<'a>(
    &'a self,
    since: Option<DateTime<Utc>>,
) -> BoxStream<'a, Result<DocumentRef, IngestionError>> {
    let stream = async_stream::try_stream! {
        let mut cql = format!(r#"space = "{}" AND type = "page""#, self.space_key);
        if let Some(since) = since {
            cql.push_str(&format!(
                r#" AND lastModified > "{}""#,
                since.format("%Y-%m-%d %H:%M")
            ));
        }
        let mut start = 0usize;
        loop {
            let resp: ConfluenceSearchResponse = self.client
                .get(format!("{}/rest/api/content/search", self.base_url))
                .query(&[("cql", &cql), ("start", &start.to_string()),
                         ("limit", &"50".to_string()),
                         ("expand", &"version,metadata.labels".to_string())])
                .send().await?.error_for_status()?.json().await?;

            let total = resp.total_size;
            let count = resp.results.len();
            for page in resp.results {
                yield confluence_page_to_ref(&self.source_id_str, &self.base_url, page);
            }
            start += count;
            if start >= total { break; }
        }
    };
    Box::pin(stream)
}
```

### 5.3 — `compute_hash` override (version-based)

```rust
async fn compute_hash(&self, doc_ref: &DocumentRef) -> Result<String, IngestionError> {
    // version number is in metadata from list_documents — no HTTP call needed
    let version = doc_ref.metadata.get("version")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| IngestionError::Connector(anyhow::anyhow!("missing version")))?;
    Ok(format!("v{version}"))
}
```

This avoids fetching full HTML just to check if content changed. Critical for large Confluence spaces. When version changes, `IncrementalLoader` then calls `fetch` for the full body.

### 5.4 — `fetch`

```rust
async fn fetch(&self, doc_ref: &DocumentRef) -> Result<RawDocument, IngestionError> {
    let resp: serde_json::Value = self.client
        .get(format!("{}/rest/api/content/{}", self.base_url, doc_ref.doc_id))
        .query(&[("expand", "body.storage")])
        .send().await?.error_for_status()?.json().await?;
    let html = resp["body"]["storage"]["value"].as_str()
        .ok_or_else(|| IngestionError::Connector(anyhow::anyhow!("missing body")))?
        .to_owned();
    Ok(RawDocument {
        doc_ref: doc_ref.clone(),
        content: html.into_bytes().into(),
        content_type: "text/html".into(),
    })
}
```

---

## Phase 6: `ParserRegistry` (`rag-parsers`)

### 6.1 — `DocumentParser` trait

```rust
#[async_trait]
pub trait DocumentParser: Send + Sync {
    fn supported_types(&self) -> &[&str];
    async fn parse(&self, doc: &RawDocument) -> Result<ParsedDocument, IngestionError>;
}

#[derive(Debug)]
pub struct ParsedDocument {
    pub doc_ref: DocumentRef,
    pub sections: Vec<Section>,
}

#[derive(Debug)]
pub struct Section {
    pub title: Option<String>,
    pub text: String,
    pub page: Option<u32>,
    pub metadata: HashMap<String, serde_json::Value>,
}
```

### 6.2 — `ParserRegistry`

```rust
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

    pub async fn parse(&self, doc: &RawDocument) -> Result<ParsedDocument, IngestionError> {
        self.parsers
            .get(&doc.content_type)
            .ok_or_else(|| IngestionError::UnsupportedType(doc.content_type.clone()))?
            .parse(doc)
            .await
    }
}
```

Dispatch: `HashMap<String, Arc<dyn DocumentParser>>`. Key is exact MIME type string. `Arc<dyn DocumentParser>` allows one parser instance to register under multiple keys (e.g. `text/markdown` and `text/x-markdown`) without cloning the impl.

### 6.3 — Parser impls (stubs for Phase 1)

```rust
pub struct MarkdownParser;
#[async_trait]
impl DocumentParser for MarkdownParser {
    fn supported_types(&self) -> &[&str] { &["text/markdown"] }
    async fn parse(&self, doc: &RawDocument) -> Result<ParsedDocument, IngestionError> {
        let text = String::from_utf8_lossy(&doc.content).into_owned();
        Ok(ParsedDocument {
            doc_ref: doc.doc_ref.clone(),
            sections: vec![Section { title: None, text, page: None, metadata: HashMap::new() }],
        })
    }
}

pub struct HtmlParser;   // use `scraper` crate, strip tags
pub struct PdfParser;    // use `pdf-extract` or `lopdf`
```

---

## Phase 7: `IncrementalLoader` — Main Loop (`rag-pipeline`)

### 7.1 — Struct

```rust
pub struct IncrementalLoader {
    connector: Arc<dyn SourceConnector>,
    state_store: Arc<dyn StateStore>,
    parser_registry: Arc<ParserRegistry>,
    pipeline: Arc<dyn IngestionPipeline>,  // chunk → embed → upsert
    model_id: String,
}
```

### 7.2 — Serial vs Batch: the tradeoff

**Serial (one doc at a time):**
```
for each ref: hash → skip-or-fetch → parse → chunk → embed → upsert → state_upsert
```

**Batch:**
```
collect N refs → compute hashes in parallel → filter changed → fetch all → chunk all → embed batch → upsert all → state batch
```

For incremental loading, **serial is correct by default**:
- Deltas are small (1–50 docs per run). Batching overhead exceeds benefit.
- Serial means each doc's state is committed before the next. On crash, partial progress is preserved exactly — restart skips already-done docs.
- Batch embed is only worth it if the embedder has significant per-call overhead (e.g. remote API with rate-limits). Use serial until embedder benchmarks show batch is faster.
- If batch becomes needed: collect `Vec<DocumentRef>` from stream, call `futures::future::join_all` for hashes, filter, then batch embed.

### 7.3 — Main loop

```rust
pub async fn run(
    &self,
    since: Option<DateTime<Utc>>,
) -> Result<LoadResult, IngestionError> {
    let mut result = LoadResult::default();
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
                    status: IngestionStatus::Failed,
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
) -> Result<(), IngestionError> {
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
    self.pipeline.process(&parsed).await?;  // chunk → embed → upsert vector store

    let is_new = state.is_none();
    self.state_store.upsert(&IngestionState {
        source_id: doc_ref.source_id.clone(),
        doc_id: doc_ref.doc_id.clone(),
        content_hash: current_hash,
        embedding_model_id: self.model_id.clone(),
        last_ingested_at: Utc::now(),
        status: IngestionStatus::Success,
        error: None,
    }).await?;

    if is_new { result.new += 1; } else { result.updated += 1; }
    Ok(())
}
```

---

## Phase 8: `SourceRegistry` + Orchestration (`rag-pipeline`)

### 8.1 — Struct

```rust
pub struct SourceRegistry {
    connectors: HashMap<String, Arc<dyn SourceConnector>>,
    state_store: Arc<dyn StateStore>,
    parser_registry: Arc<ParserRegistry>,
    pipeline: Arc<dyn IngestionPipeline>,
    model_id: String,
}
```

`Arc<dyn SourceConnector>` in the map — not generic. Rationale: registry holds connectors of different concrete types simultaneously. Generics force monomorphisation to one type. `Arc<dyn Trait>` allows `HashMap<String, Arc<dyn SourceConnector>>` containing `LocalFileConnector`, `ConfluenceConnector`, etc. Vtable dispatch cost is negligible vs I/O.

### 8.2 — API

```rust
impl SourceRegistry {
    pub fn register(&mut self, connector: Arc<dyn SourceConnector>) {
        self.connectors.insert(connector.source_id().to_string(), connector);
    }

    pub async fn run_all(
        &self,
        since: Option<DateTime<Utc>>,
    ) -> HashMap<String, Result<LoadResult, IngestionError>> {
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
    ) -> Result<LoadResult, IngestionError> {
        let connector = self.connectors.get(source_id)
            .ok_or_else(|| IngestionError::Connector(anyhow::anyhow!("unknown source: {source_id}")))?;
        self.make_loader(Arc::clone(connector)).run(since).await
    }

    fn make_loader(&self, connector: Arc<dyn SourceConnector>) -> IncrementalLoader {
        IncrementalLoader {
            connector,
            state_store: Arc::clone(&self.state_store),
            parser_registry: Arc::clone(&self.parser_registry),
            pipeline: Arc::clone(&self.pipeline),
            model_id: self.model_id.clone(),
        }
    }
}
```

`run_all` is sequential by default (one source at a time). To parallelise across sources: `futures::future::join_all(self.connectors.iter().map(...))`. Keep sequential in Phase 1 — SQLite is single-writer anyway.

---

## Phase 9: Reconciliation — Finding Stale Docs

Reconciliation catches docs deleted from the source but still in state store (and therefore still in the vector store).

### 9.1 — Flow

```rust
pub async fn reconcile(
    &self,
    source_id: &str,
) -> Result<u32, IngestionError> {
    let connector = self.connectors.get(source_id)
        .ok_or_else(|| IngestionError::Connector(anyhow::anyhow!("unknown source")))?;

    // Collect all doc_ids currently in source (full scan, no since filter)
    let live_ids: HashSet<String> = {
        let mut stream = connector.list_documents(None);
        let mut ids = HashSet::new();
        while let Some(r) = stream.next().await {
            ids.insert(r?.doc_id);
        }
        ids
    };

    // Find state entries not in live set
    let stored = self.state_store.list_by_source(source_id).await?;
    let mut deleted = 0u32;
    for state in stored {
        if !live_ids.contains(&state.doc_id) {
            self.state_store.mark_deleted(source_id, &state.doc_id).await?;
            self.pipeline.delete(&state.doc_id).await?;  // remove from vector store
            deleted += 1;
        }
    }
    Ok(deleted)
}
```

`mark_deleted` sets `status = 'deleted'` in SQLite (soft delete). A separate cleanup job can hard-delete after a retention window. Run reconciliation on a slower schedule (e.g. daily) vs the incremental loop (e.g. every 15 min).

---

## Phase 10: Cursor-Based Polling (Phase 2)

### 10.1 — Where cursors live

Cursors stored in `state_store` via `get_cursor`/`set_cursor` (see Phase 3 schema). Same SQLite file, `source_cursors` table. Avoids a second file and cross-file transaction complexity.

### 10.2 — Cursor-aware run in `SourceRegistry`

```rust
pub async fn run_with_cursor(
    &self,
    source_id: &str,
) -> Result<LoadResult, IngestionError> {
    let since = self.state_store.get_cursor(source_id).await?;
    let run_start = Utc::now();

    let loader = self.make_loader(
        Arc::clone(self.connectors.get(source_id)
            .ok_or_else(|| IngestionError::Connector(anyhow::anyhow!("unknown source")))?
        )
    );
    let result = loader.run(since).await?;

    // Only advance cursor if run fully succeeded (no failed docs, or accept partial)
    if result.failed == 0 {
        self.state_store.set_cursor(source_id, run_start).await?;
    }
    Ok(result)
}
```

Key: capture `run_start` before the run, not after. This avoids a race where a doc modified during the run falls in the gap between run-end and next cursor. Over-fetch is safe; under-fetch misses changes.

### 10.3 — Passing `since` down

`since: Option<DateTime<Utc>>` flows: `SourceRegistry::run_with_cursor` → `IncrementalLoader::run(since)` → `connector.list_documents(since)`. Each connector interprets it natively:
- `LocalFileConnector`: `mtime > since`
- `ConfluenceConnector`: CQL `lastModified > since`
- Future S3 connector: `LastModified > since` in ListObjectsV2

Phase 2 default: call `run_with_cursor` for each source that has reliable change signals (Confluence, S3). Keep `run_all` (no cursor) for local files where `mtime` can be unreliable after `rsync`.

---

## Phase 11: Testing Strategy

### 11.1 — Trait-based mocking

Define `MockConnector` in `rag-connectors/src/mock.rs` behind `#[cfg(test)]`:

```rust
pub struct MockConnector {
    pub source_id: String,
    pub refs: Vec<DocumentRef>,
    pub content_map: HashMap<String, bytes::Bytes>,
    pub hash_map: HashMap<String, String>,
}
#[async_trait]
impl SourceConnector for MockConnector {
    fn source_id(&self) -> &str { &self.source_id }
    fn list_documents<'a>(&'a self, since: Option<DateTime<Utc>>) -> BoxStream<'a, ...> {
        let filtered: Vec<_> = self.refs.iter()
            .filter(|r| since.map_or(true, |s| r.last_modified > s))
            .cloned().collect();
        Box::pin(futures::stream::iter(filtered.into_iter().map(Ok)))
    }
    async fn fetch(&self, doc_ref: &DocumentRef) -> Result<RawDocument, IngestionError> {
        Ok(RawDocument { doc_ref: doc_ref.clone(),
            content: self.content_map[&doc_ref.doc_id].clone(),
            content_type: "text/markdown".into() })
    }
    async fn compute_hash(&self, doc_ref: &DocumentRef) -> Result<String, IngestionError> {
        Ok(self.hash_map[&doc_ref.doc_id].clone())
    }
}
```

Same approach for `MockStateStore` — `HashMap<(String,String), IngestionState>` in memory.

### 11.2 — Test cases

```
IncrementalLoader tests:
  - unchanged doc → skipped (hash same, model same)
  - hash changed → updated
  - new doc → new count incremented
  - model changed, hash same → triggers re-embed
  - connector error → failed count, state written with status=Failed
  - since filter: mock with old + new refs, run with since, only new processed

LocalFileConnector tests (integration):
  - create temp dir with files, call list_documents(None) → all returned
  - call list_documents(since=now-1s) → only recently modified
  - fetch returns correct content_type per extension
  - missing file → error propagates

ParserRegistry tests:
  - registered type → correct parser called
  - unregistered type → UnsupportedType error
  - MarkdownParser: input "# Hello\nworld" → section with text preserved

Reconciliation tests:
  - state has 3 docs, connector returns 2 → 1 mark_deleted called
  - all live → 0 deleted

Cursor tests:
  - set_cursor, then get_cursor → same timestamp returned
  - failed run → cursor not advanced
```

### 11.3 — Test organization

```
rag-pipeline/tests/
  incremental_loader.rs    # unit tests, mock connector + state store
  source_registry.rs       # run_all, run_one, register
  reconciliation.rs

rag-connectors/tests/
  local_file.rs            # uses tempfile::TempDir

rag-parsers/tests/
  parser_registry.rs
  markdown_parser.rs
  html_parser.rs

rag-state/tests/
  sqlite_state_store.rs    # uses sqlx::test with in-memory SQLite
```

Use `sqlx::test` attribute for async DB tests with automatic pool setup and rollback.

---

## Implementation Order

| Phase | What | Dependency |
|---|---|---|
| 0 | Workspace + `rag-types` crate | None |
| 1 | `StateStore` trait + SQLite impl | `rag-types` |
| 2 | `SourceConnector` trait + `MockConnector` | `rag-types` |
| 3 | `IncrementalLoader` + tests with mocks | traits from 1+2 |
| 4 | `LocalFileConnector` + integration tests | `SourceConnector` trait |
| 5 | `ParserRegistry` + `MarkdownParser` | `rag-types` |
| 6 | `SourceRegistry` + orchestration | `IncrementalLoader` |
| 7 | `ConfluenceConnector` | `SourceConnector` trait |
| 8 | `HtmlParser`, `PdfParser` | `DocumentParser` trait |
| 9 | Reconciliation logic | `StateStore.list_by_source` |
| 10 | Cursor support (Phase 2) | `StateStore.{get,set}_cursor` |
| 11 | `rag-cli` binary + wiring | All crates |

---

## Key Rust-specific Decisions Summary

- `BoxStream<'a, Result<DocumentRef, IngestionError>>` for `list_documents` — lazy pagination, works with `while let Some(x) = stream.next().await`
- `async-trait` crate until RPITIT is stable in traits
- `Arc<dyn SourceConnector>` in registry — enables mixed concrete types in one `HashMap`
- `Arc<dyn DocumentParser>` in `ParserRegistry` — same reason, one impl serves multiple MIME keys
- Serial per-doc loop in `IncrementalLoader` — crash safety, small delta size, SQLite single-writer constraint
- Cursors in `StateStore` (same SQLite file) — no cross-file transactions
- `bytes::Bytes` for `RawDocument.content` — zero-copy, ref-counted, passes between tasks without clone
- `async_stream::try_stream!` macro — imperative pagination loops become `Stream` without hand-rolling `poll_next`
- `tracing` crate (not `log`) — structured spans per doc, source, source_id fields
