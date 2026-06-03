# Batch Document Loading

## Overview

Batch loading is the mechanism for processing a large, known set of documents in one run. It is the starting point for any new corpus and the mechanism used whenever embeddings need to be fully regenerated (e.g. when swapping the embedding model).

Key priorities for batch loading, distinct from incremental loading:
- **Throughput** — process as many documents as possible per unit of time; batching and parallelism are first-class concerns
- **Resumability** — a job that fails halfway through should restart from where it stopped, not from the beginning
- **Deduplication** — skip documents that are already ingested with the same content hash and model version
- **Observability** — large batch jobs need progress reporting and a final summary

---

## Sources of Input

A batch job can be driven from three input types, all producing the same `DocumentRef` stream:

```python
class BatchSource(ABC):
    """Produces a finite, enumerable stream of document references."""

    @abstractmethod
    def list_documents(self) -> Iterator[DocumentRef]:
        ...

    @abstractmethod
    def total_count(self) -> Optional[int]:
        """Return total document count if cheaply knowable, else None."""
        ...


class DirectoryBatchSource(BatchSource):
    """Recursively walk a local directory for matching file types."""

    def __init__(self, directory: Path, extensions: list[str], source_id: str):
        self.directory = directory
        self.extensions = extensions
        self.source_id = source_id

    def list_documents(self) -> Iterator[DocumentRef]:
        for path in sorted(self.directory.rglob("*")):
            if path.suffix not in self.extensions:
                continue
            yield DocumentRef(
                source_id=self.source_id,
                doc_id=str(path.relative_to(self.directory)),
                title=path.stem,
                last_modified=datetime.fromtimestamp(path.stat().st_mtime),
                metadata={"absolute_path": str(path)},
            )

    def total_count(self) -> Optional[int]:
        return sum(1 for p in self.directory.rglob("*") if p.suffix in self.extensions)


class ManifestBatchSource(BatchSource):
    """Load from an explicit manifest file — a JSON or CSV list of paths or URLs."""

    def __init__(self, manifest_path: Path, source_id: str):
        self.manifest_path = manifest_path
        self.source_id = source_id
        self._entries: list[dict] = self._load()

    def _load(self) -> list[dict]:
        with open(self.manifest_path) as f:
            return json.load(f)  # [{path, title, metadata}, ...]

    def list_documents(self) -> Iterator[DocumentRef]:
        for entry in self._entries:
            path = Path(entry["path"])
            yield DocumentRef(
                source_id=self.source_id,
                doc_id=entry.get("id", str(path)),
                title=entry.get("title", path.stem),
                last_modified=datetime.fromtimestamp(path.stat().st_mtime),
                metadata=entry.get("metadata", {}),
            )

    def total_count(self) -> Optional[int]:
        return len(self._entries)


class SourceConnectorBatchSource(BatchSource):
    """
    Wraps any SourceConnector (Confluence, Google Drive, etc.) for use in a batch job.
    Calls list_documents() with no since= cursor — returns everything.
    """

    def __init__(self, connector: SourceConnector):
        self.connector = connector

    def list_documents(self) -> Iterator[DocumentRef]:
        yield from self.connector.list_documents(since=None)

    def total_count(self) -> Optional[int]:
        return None  # remote sources rarely expose a cheap count
```

---

## Batch Job State

Each document's processing state is tracked in the same `StateStore` used by incremental loading. This is what enables resumability and deduplication across both modes.

```python
@dataclass
class BatchJobConfig:
    job_id: str                   # unique per run, e.g. UUID or timestamp
    source_id: str
    embedding_model_id: str
    force_reembed: bool = False   # if True, re-process even if hash matches (model swap)
    batch_size: int = 64          # number of chunks sent to embedder at once
    max_workers: int = 4          # number of parallel document-fetch+parse+chunk workers
    dry_run: bool = False         # report what would be done, without writing anything


@dataclass
class BatchJobResult:
    job_id: str
    total_seen: int
    processed: int      # newly ingested or updated
    skipped: int        # already up-to-date
    failed: int
    duration_seconds: float
    failures: list[tuple[str, str]]  # [(doc_id, error_message), ...]
```

---

## Batch Loader

```python
class BatchLoader:
    def __init__(
        self,
        source: BatchSource,
        connector: SourceConnector,
        parser_registry: ParserRegistry,
        chunker: Chunker,
        embedder: Embedder,
        vector_store: VectorStore,
        state_store: StateStore,
        config: BatchJobConfig,
    ):
        self.source = source
        self.connector = connector
        self.parser_registry = parser_registry
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store
        self.state_store = state_store
        self.config = config

    def run(self) -> BatchJobResult:
        start = time.monotonic()
        total_seen = processed = skipped = failed = 0
        failures = []

        total = self.source.total_count()
        refs = list(self.source.list_documents())
        total_seen = len(refs)

        # Filter to only what needs processing before touching workers
        to_process, to_skip = self._partition(refs)
        skipped = len(to_skip)

        if self.config.dry_run:
            print(f"[dry-run] Would process {len(to_process)}, skip {skipped}")
            return BatchJobResult(
                job_id=self.config.job_id,
                total_seen=total_seen,
                processed=0,
                skipped=skipped,
                failed=0,
                duration_seconds=time.monotonic() - start,
                failures=[],
            )

        # Process in parallel, embed in batches
        chunk_buffer: list[Chunk] = []

        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            futures = {executor.submit(self._load_and_chunk, ref): ref for ref in to_process}

            for future in as_completed(futures):
                ref = futures[future]
                try:
                    chunks, content_hash = future.result()
                    chunk_buffer.extend(chunks)

                    # Flush buffer when it reaches embedding batch size
                    if len(chunk_buffer) >= self.config.batch_size:
                        self._flush(chunk_buffer)
                        chunk_buffer.clear()

                    self.state_store.upsert(IngestionState(
                        source_id=ref.source_id,
                        doc_id=ref.doc_id,
                        content_hash=content_hash,
                        embedding_model_id=self.config.embedding_model_id,
                        last_ingested_at=datetime.now(),
                        status="success",
                    ))
                    processed += 1

                except Exception as e:
                    self.state_store.upsert(IngestionState(
                        source_id=ref.source_id,
                        doc_id=ref.doc_id,
                        content_hash="",
                        embedding_model_id=self.config.embedding_model_id,
                        last_ingested_at=datetime.now(),
                        status="failed",
                        error=str(e),
                    ))
                    failures.append((ref.doc_id, str(e)))
                    failed += 1

        # Flush any remaining chunks
        if chunk_buffer:
            self._flush(chunk_buffer)

        return BatchJobResult(
            job_id=self.config.job_id,
            total_seen=total_seen,
            processed=processed,
            skipped=skipped,
            failed=failed,
            duration_seconds=time.monotonic() - start,
            failures=failures,
        )

    def _partition(self, refs: list[DocumentRef]) -> tuple[list[DocumentRef], list[DocumentRef]]:
        """Split refs into (needs processing, can skip) based on state store."""
        to_process, to_skip = [], []

        for ref in refs:
            if self.config.force_reembed:
                to_process.append(ref)
                continue

            state = self.state_store.get(ref.source_id, ref.doc_id)
            if not state:
                to_process.append(ref)
                continue

            # Re-process if embedding model has changed
            if state.embedding_model_id != self.config.embedding_model_id:
                to_process.append(ref)
                continue

            # Re-process if content has changed
            current_hash = self.connector.compute_hash(ref)
            if state.content_hash != current_hash:
                to_process.append(ref)
            else:
                to_skip.append(ref)

        return to_process, to_skip

    def _load_and_chunk(self, ref: DocumentRef) -> tuple[list[Chunk], str]:
        """Fetch, parse, and chunk a single document. Returns chunks + content hash."""
        raw_doc = self.connector.fetch(ref)
        content_hash = sha256(raw_doc.content).hexdigest()
        parsed = self.parser_registry.parse(raw_doc)
        chunks = self.chunker.chunk(parsed)
        return chunks, content_hash

    def _flush(self, chunks: list[Chunk]) -> None:
        """Embed a batch of chunks and upsert to the vector store."""
        embeddings = self.embedder.embed_batch([c.text for c in chunks])
        self.vector_store.upsert_batch(list(zip(chunks, embeddings)))
```

---

## Model Swap — Full Re-ingestion

When swapping embedding models, pass `force_reembed=True` and a new `embedding_model_id`. The loader re-processes every document regardless of content hash, writing new vectors under the new model's collection. Old vectors remain live until the new collection is fully built and promoted.

```python
config = BatchJobConfig(
    job_id=f"reembed-{datetime.now().isoformat()}",
    source_id="local-pdfs",
    embedding_model_id="bge-m3-v1",     # new model
    force_reembed=True,                  # ignore hash matches
    batch_size=64,
    max_workers=4,
)

loader = BatchLoader(source=..., config=config, ...)
result = loader.run()

print(f"Re-embedded {result.processed} documents in {result.duration_seconds:.1f}s")
print(f"Failed: {result.failed}")
for doc_id, err in result.failures:
    print(f"  {doc_id}: {err}")
```

---

## Usage Examples

### Initial corpus load from a directory

```python
source = DirectoryBatchSource(
    directory=Path("./docs"),
    extensions=[".pdf", ".md", ".html"],
    source_id="local-docs",
)

config = BatchJobConfig(
    job_id="initial-load-2025-01-01",
    source_id="local-docs",
    embedding_model_id="nomic-embed-text-v1.5",
    batch_size=64,
    max_workers=4,
)

loader = BatchLoader(
    source=source,
    connector=LocalFileConnector(Path("./docs"), [".pdf", ".md", ".html"], "local-docs"),
    parser_registry=parsers,
    chunker=RecursiveChunker(chunk_size=512, overlap=64),
    embedder=OllamaEmbedder("nomic-embed-text-v1.5"),
    vector_store=QdrantStore(collection="docs-nomic-v1.5"),
    state_store=SQLiteStateStore("ingestion_state.db"),
    config=config,
)

result = loader.run()
```

### Load from an explicit manifest

```python
source = ManifestBatchSource(
    manifest_path=Path("./ingest_manifest.json"),
    source_id="curated-docs",
)
```

### Load all documents from a Confluence space

```python
confluence = ConfluenceConnector(base_url="...", token="...", space_key="ENG")

source = SourceConnectorBatchSource(connector=confluence)

config = BatchJobConfig(
    job_id="confluence-initial-load",
    source_id="confluence",
    embedding_model_id="nomic-embed-text-v1.5",
    batch_size=32,   # smaller — HTML is heavier to parse
    max_workers=2,   # respect Confluence rate limits
)
```

### Dry run to preview what would be processed

```python
config = BatchJobConfig(
    ...,
    dry_run=True,
)
result = loader.run()
# prints: [dry-run] Would process 847, skip 153
```

---

## How Batch and Incremental Loading Relate

Batch and incremental loading are not separate systems — they share the same `StateStore`, `ParserRegistry`, `Chunker`, `Embedder`, and `VectorStore`. The difference is only in how documents are discovered and in the processing strategy (bulk + parallel vs. delta + event-driven).

```
BatchLoader      ──┐
                   ├──► StateStore ──► deduplication decisions
IncrementalLoader ──┘        │
                             ▼
                    ParserRegistry → Chunker → Embedder → VectorStore
```

A document ingested by the batch loader will be correctly skipped by the incremental loader on the next run, and vice versa. The `content_hash + embedding_model_id` pair is the universal deduplication key across both modes.

---

## Key Design Decisions

**Partition before processing.** The `_partition` step runs before any workers are started, so the expensive fetch+parse+chunk work is never done for documents that don't need it.

**Chunk buffering across documents.** Chunks from multiple documents are buffered together and flushed at `batch_size`. This means the embedder always receives full batches regardless of how short individual documents are, maximising GPU/API throughput.

**State is written per document, not per job.** If a job fails after processing 600 of 1000 documents, the next run skips the 600 already done and resumes from document 601. There is no job-level checkpoint — the state store is the checkpoint.

**`force_reembed` vs. normal deduplication.** Normal runs skip based on content hash. `force_reembed=True` skips only the partition check, not the actual embedding work. Use it exclusively for model swaps.

**`max_workers` is for I/O parallelism, not embedding parallelism.** Workers fetch and parse documents concurrently. The embedder itself is called serially on batches — the embedder's own internal batching and hardware (GPU) handles its parallelism.
