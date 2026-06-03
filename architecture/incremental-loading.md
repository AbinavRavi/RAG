# Incremental Data Loading

## Overview

The ingestion system uses two approaches in combination:

1. **Batch Load** — initial corpus load with content hash deduplication
2. **Incremental Load** — periodic updates that only process new or changed documents

The core problem incremental loading solves: given a source of documents, on repeated runs, only process what has actually changed.

---

## Approach Options

### Approach A — Polling with a State Store (SQLite)

Maintain a local SQLite database recording every ingested document: its source, a unique ID within that source, a content hash, and when it was last processed. On each run, list all documents from the source, compare against the state table, and only process rows where the hash has changed or the document is new.

**Pros:**
- Zero infrastructure beyond a single SQLite file on disk
- Easy to inspect with any SQLite browser
- Supports resumability naturally
- Content hash (not timestamp) is the source of truth — correctly handles reverted files

**Cons:**
- Single-writer; becomes a bottleneck when parallelising across machines
- Must scan all documents to detect changes — expensive at very large scale

**Scaling path:** Replace SQLite with PostgreSQL when concurrent writers are needed, then introduce a work queue (NATS JetStream) between discovery and processing.

---

### Approach B — Cursor-based Polling (Source-provided Change Signals)

Instead of hashing everything yourself, lean on what each source already provides. Filesystems expose `mtime`. The Confluence API has a `lastModified` field and supports CQL queries like `lastModified > '2025-01-01'`. S3 has `LastModified` on objects.

Store a "last synced at" cursor per source. On each run, only ask the source for documents changed since that cursor.

**Pros:**
- Dramatically more efficient at scale — instead of listing 50k docs and hashing them, ask "what changed in the last hour?" and get back a small delta
- Works well with APIs that have native change detection

**Cons:**
- Trusts the source's change signals to be accurate (`mtime` can be wrong after `rsync` or `cp -p`)
- Requires a periodic full reconciliation pass to catch drift

**Best used as:** A layer on top of Approach A — use the cursor for efficiency, fall back to full hash reconciliation periodically.

---

### Approach C — Event-driven (Webhooks / File System Watchers)

The source notifies the system when something changes rather than the system polling. Confluence supports webhooks on page create/update/delete. Local filesystems expose `inotify` (Linux) / `FSEvents` (macOS).

**Pros:**
- Lowest possible latency — near real-time ingestion

**Cons:**
- Fragile: if the service is down when an event fires, the event is lost
- Always needs a polling-based fallback to catch missed events
- Operational complexity not justified as a foundation

**Best used as:** A performance optimisation added later on top of Approach A/B, not as the base mechanism.

---

## Recommended Path

| Phase | Approach | When |
|---|---|---|
| Phase 1 | SQLite + content hash (Approach A) | Starting out |
| Phase 2 | Cursor-based polling per source (Approach B) | As each source is added |
| Phase 3 | PostgreSQL state store | When concurrent writers are needed |
| Phase 4 | Work queue (NATS JetStream) between discovery and processing | High-throughput scale |
| Phase 5 | Event-driven as optional layer | Low-latency requirement |

---

## Interface Design

### Core Data Types

```python
@dataclass
class DocumentRef:
    source_id: str          # e.g. "confluence-eng", "local-pdfs"
    doc_id: str             # unique within source (path, page ID, URL, etc.)
    title: str
    last_modified: datetime
    metadata: dict          # source-specific extras (author, space, tags, etc.)

@dataclass
class RawDocument:
    ref: DocumentRef
    content: bytes
    content_type: str       # "application/pdf", "text/markdown", "text/html"

@dataclass
class IngestionState:
    source_id: str
    doc_id: str
    content_hash: str       # SHA-256 of raw content
    embedding_model_id: str # which model produced the embeddings
    last_ingested_at: datetime
    status: Literal["success", "failed", "pending"]
    error: Optional[str]
```

### Core Abstractions

```python
class SourceConnector(ABC):
    """Knows how to talk to one type of source."""

    @abstractmethod
    def list_documents(self, since: Optional[datetime] = None) -> Iterator[DocumentRef]:
        """List all documents, optionally only those changed since a datetime."""
        ...

    @abstractmethod
    def fetch(self, ref: DocumentRef) -> RawDocument:
        """Fetch the full raw content of a document."""
        ...

    def compute_hash(self, ref: DocumentRef) -> str:
        """
        Default: fetch content and hash it.
        Override for efficiency — e.g. Confluence can use version number,
        S3 can use ETag — avoiding a full download just to check for changes.
        """
        doc = self.fetch(ref)
        return sha256(doc.content).hexdigest()


class StateStore(ABC):
    """Tracks what has been ingested and when."""

    @abstractmethod
    def get(self, source_id: str, doc_id: str) -> Optional[IngestionState]:
        ...

    @abstractmethod
    def upsert(self, state: IngestionState) -> None:
        ...

    @abstractmethod
    def mark_deleted(self, source_id: str, doc_id: str) -> None:
        ...

    @abstractmethod
    def list_by_source(self, source_id: str) -> Iterator[IngestionState]:
        """Used for reconciliation — find docs in state that no longer exist in source."""
        ...
```

### The Incremental Loading Loop (source-agnostic)

```python
class IncrementalLoader:
    def __init__(self, connector: SourceConnector, state_store: StateStore, pipeline: IngestionPipeline):
        self.connector = connector
        self.state_store = state_store
        self.pipeline = pipeline  # chunk → embed → upsert

    def run(self, since: Optional[datetime] = None) -> LoadResult:
        new, updated, skipped, failed = 0, 0, 0, 0

        for ref in self.connector.list_documents(since=since):
            try:
                state = self.state_store.get(ref.source_id, ref.doc_id)
                current_hash = self.connector.compute_hash(ref)

                if state and state.content_hash == current_hash \
                          and state.embedding_model_id == self.pipeline.model_id:
                    skipped += 1
                    continue  # unchanged, same model — skip

                doc = self.connector.fetch(ref)
                self.pipeline.process(doc)  # chunk → embed → upsert to vector store

                self.state_store.upsert(IngestionState(
                    source_id=ref.source_id,
                    doc_id=ref.doc_id,
                    content_hash=current_hash,
                    embedding_model_id=self.pipeline.model_id,
                    last_ingested_at=datetime.now(),
                    status="success",
                ))
                new += 1 if not state else 0
                updated += 1 if state else 0

            except Exception as e:
                self.state_store.upsert(IngestionState(..., status="failed", error=str(e)))
                failed += 1

        return LoadResult(new=new, updated=updated, skipped=skipped, failed=failed)
```

---

## Concrete Source Connectors

### Local Files (PDF and Markdown)

One class handles both — parameterised by file extensions. The content type differs but the loading logic is identical.

```python
class LocalFileConnector(SourceConnector):
    def __init__(self, directory: Path, extensions: list[str], source_id: str):
        self.directory = directory
        self.extensions = extensions  # e.g. [".pdf"] or [".md", ".mdx"]
        self.source_id = source_id

    def list_documents(self, since=None) -> Iterator[DocumentRef]:
        for path in self.directory.rglob("*"):
            if path.suffix not in self.extensions:
                continue
            mtime = datetime.fromtimestamp(path.stat().st_mtime)
            if since and mtime < since:
                continue
            yield DocumentRef(
                source_id=self.source_id,
                doc_id=str(path.relative_to(self.directory)),
                title=path.stem,
                last_modified=mtime,
                metadata={"absolute_path": str(path)},
            )

    def fetch(self, ref: DocumentRef) -> RawDocument:
        path = self.directory / ref.doc_id
        content_type = "application/pdf" if path.suffix == ".pdf" else "text/markdown"
        return RawDocument(ref=ref, content=path.read_bytes(), content_type=content_type)

    # compute_hash: uses default (fetch + sha256). Appropriate for local files.
```

### Confluence

Uses version number as a change signal in `compute_hash` — avoids fetching full page HTML just to check whether it changed.

```python
class ConfluenceConnector(SourceConnector):
    def __init__(self, base_url: str, token: str, space_key: str):
        self.base_url = base_url
        self.headers = {"Authorization": f"Bearer {token}"}
        self.space_key = space_key

    def list_documents(self, since=None) -> Iterator[DocumentRef]:
        cql = f'space = "{self.space_key}" AND type = "page"'
        if since:
            cql += f' AND lastModified > "{since.strftime("%Y-%m-%d %H:%M")}"'

        start = 0
        while True:
            resp = requests.get(
                f"{self.base_url}/rest/api/content/search",
                params={"cql": cql, "start": start, "limit": 50,
                        "expand": "version,metadata.labels"},
                headers=self.headers,
            )
            resp.raise_for_status()
            data = resp.json()

            for page in data["results"]:
                yield DocumentRef(
                    source_id="confluence",
                    doc_id=page["id"],
                    title=page["title"],
                    last_modified=datetime.fromisoformat(page["version"]["when"]),
                    metadata={
                        "version": page["version"]["number"],
                        "space": self.space_key,
                        "url": f"{self.base_url}/wiki{page['_links']['webui']}",
                    },
                )

            if data["start"] + len(data["results"]) >= data["totalSize"]:
                break
            start += 50

    def compute_hash(self, ref: DocumentRef) -> str:
        # Version number is a reliable change signal — avoids a full content fetch
        return f"v{ref.metadata['version']}"

    def fetch(self, ref: DocumentRef) -> RawDocument:
        resp = requests.get(
            f"{self.base_url}/rest/api/content/{ref.doc_id}",
            params={"expand": "body.storage"},
            headers=self.headers,
        )
        resp.raise_for_status()
        html = resp.json()["body"]["storage"]["value"]
        return RawDocument(ref=ref, content=html.encode(), content_type="text/html")
```

---

## Expanding to Multiple Sources and Doc Types

Sources and document types are expanded independently across two separate registries.

### Source Registry

Adding a new source = implement `SourceConnector` and register it. No other code changes.

```python
class SourceRegistry:
    def __init__(self, state_store: StateStore, pipeline: IngestionPipeline):
        self._connectors: dict[str, SourceConnector] = {}
        self.state_store = state_store
        self.pipeline = pipeline

    def register(self, connector: SourceConnector) -> None:
        self._connectors[connector.source_id] = connector

    def run_all(self, since: Optional[datetime] = None) -> dict[str, LoadResult]:
        results = {}
        for source_id, connector in self._connectors.items():
            loader = IncrementalLoader(connector, self.state_store, self.pipeline)
            results[source_id] = loader.run(since=since)
        return results

    def run_one(self, source_id: str, since: Optional[datetime] = None) -> LoadResult:
        loader = IncrementalLoader(self._connectors[source_id], self.state_store, self.pipeline)
        return loader.run(since=since)


# Registration — each source is independent
registry = SourceRegistry(
    state_store=SQLiteStateStore("ingestion_state.db"),
    pipeline=IngestionPipeline(embedder=OllamaEmbedder("nomic-embed-text")),
)

registry.register(LocalFileConnector(Path("./docs/pdfs"), [".pdf"], "local-pdfs"))
registry.register(LocalFileConnector(Path("./docs/wiki"), [".md", ".mdx"], "local-markdown"))
registry.register(ConfluenceConnector(base_url="...", token="...", space_key="ENG"))
registry.register(GoogleDriveConnector(credentials="...", folder_id="..."))

registry.run_all()
```

### Parser Registry

A connector always produces a `RawDocument` with a `content_type`. A separate parser layer maps content types to text extraction logic. This means a `GoogleDriveConnector` can handle PDFs, DOCX, and Slides without knowing anything about parsing.

Adding a new document type = implement `DocumentParser` and register it. No connector changes needed.

```python
class DocumentParser(ABC):
    @abstractmethod
    def supported_types(self) -> list[str]:
        ...

    @abstractmethod
    def parse(self, doc: RawDocument) -> ParsedDocument:
        """Returns extracted plain text structured into sections."""
        ...


@dataclass
class ParsedDocument:
    ref: DocumentRef
    sections: list[Section]


@dataclass
class Section:
    title: Optional[str]
    text: str
    page: Optional[int]
    metadata: dict


class ParserRegistry:
    def __init__(self):
        self._parsers: dict[str, DocumentParser] = {}

    def register(self, parser: DocumentParser):
        for content_type in parser.supported_types():
            self._parsers[content_type] = parser

    def parse(self, doc: RawDocument) -> ParsedDocument:
        parser = self._parsers.get(doc.content_type)
        if not parser:
            raise UnsupportedDocumentType(doc.content_type)
        return parser.parse(doc)


# Adding doc types is just registering new parsers
parsers = ParserRegistry()
parsers.register(PDFParser())       # application/pdf
parsers.register(MarkdownParser())  # text/markdown
parsers.register(HTMLParser())      # text/html
parsers.register(DocxParser())      # .docx MIME type
parsers.register(PptxParser())      # .pptx — each slide becomes a Section
parsers.register(TxtParser())       # text/plain
```

### Full Pipeline Flow

```
SourceRegistry
     │
     ▼
RawDocument (content_type set by connector)
     │
     ▼
ParserRegistry  ──►  ParsedDocument (sections with text + metadata)
     │
     ▼
Chunker  ──►  Chunks (with inherited metadata)
     │
     ▼
Embedder  ──►  Vectors
     │
     ▼
VectorStore  ◄──  StateStore (deduplication before processing)
```

---

## Key Design Principles

**Connectors don't parse, parsers don't fetch.** A `GoogleDriveConnector` returns bytes and a content type. A `DocxParser` converts bytes to text. Neither knows about the other.

**The state store is the source of truth for what has been ingested.** Content hash + model ID together determine whether re-processing is needed. A document with the same content but a new embedding model will be re-embedded automatically.

**Adding a source or doc type never requires changing existing code** — only registering a new implementation. This is the open/closed principle applied to the ingestion system.
