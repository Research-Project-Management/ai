"""Space-isolated Hybrid (Dense + Sparse RRF) KnowledgeStore backed by Qdrant."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from ai.shared.config.embedding import EmbeddingConfig
from ai.shared.config.llm import LLMConfig
from ai.shared.contracts.knowledge import (
    Embedder,
    KnowledgeDocumentInput,
    KnowledgeHit,
    KnowledgeStore,
)
from ai.shared.llm.embeddings import build_embedder
from ai.shared.persistence.knowledge_hybrid import build_space_filter, run_hybrid_query
from ai.shared.persistence.knowledge_snapshot import has_source_snapshot
from ai.shared.persistence.sparse_bm25 import chunk_text, compute_sparse_vector

_UPSERT_BATCH_SIZE = 128

_BI_TEMPORAL_FIELDS = (
    "valid_from",
    "valid_to",
    "recorded_at",
    "lifecycle_status",
    "supersedes_source_id",
)


def _extract_superseded_ids(doc: KnowledgeDocumentInput) -> list[str]:
    candidates: list[str] = []
    single = doc.metadata.get("supersedes_source_id")
    if isinstance(single, str):
        candidates.append(single)
    many = doc.metadata.get("supersedes_source_ids")
    if isinstance(many, Sequence) and not isinstance(many, str | bytes):
        candidates.extend(str(item) for item in many if item)
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in candidates:
        sid = raw.strip()
        if sid and sid != doc.source_id and sid not in seen:
            seen.add(sid)
            ordered.append(sid)
    return ordered


class QdrantKnowledgeStore:
    """Idempotent Qdrant vector store enforcing hard `space_id` multi-tenant filters."""

    def __init__(
        self,
        qdrant_client: AsyncQdrantClient,
        embedder: Embedder,
        *,
        collection_name: str = "kb_bge_m3",
        collection_alias: str = "",
    ) -> None:
        self._qdrant = qdrant_client
        self._embedder = embedder
        self._collection = collection_name
        self._alias = collection_alias.strip()
        self._target = self._alias or self._collection
        self._collection_ready = False
        self._init_lock = asyncio.Lock()

    async def _ensure_alias(self) -> None:
        if not self._alias or self._alias == self._collection:
            return
        aliases_res = await self._qdrant.get_aliases()
        existing = next(
            (item for item in aliases_res.aliases if item.alias_name == self._alias),
            None,
        )
        if existing is not None and existing.collection_name == self._collection:
            return

        ops: list[models.AliasOperations] = []
        if existing is not None:
            ops.append(
                models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=self._alias))
            )
        ops.append(
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=self._collection,
                    alias_name=self._alias,
                )
            )
        )
        await self._qdrant.update_collection_aliases(change_aliases_operations=ops)

    async def _ensure_payload_indexes(self) -> None:
        index_specs: tuple[
            tuple[str, models.PayloadSchemaType | models.KeywordIndexParams], ...
        ] = (
            (
                "space_id",
                models.KeywordIndexParams(
                    type=models.KeywordIndexType.KEYWORD,
                    is_tenant=True,
                ),
            ),
            ("source_id", models.PayloadSchemaType.KEYWORD),
            ("source_type", models.PayloadSchemaType.KEYWORD),
            ("source_revision", models.PayloadSchemaType.KEYWORD),
            ("content_hash", models.PayloadSchemaType.KEYWORD),
            ("ingestion_version", models.PayloadSchemaType.KEYWORD),
            ("chunk_index", models.PayloadSchemaType.INTEGER),
        )
        for field_name, schema in index_specs:
            await self._qdrant.create_payload_index(
                collection_name=self._collection,
                field_name=field_name,
                field_schema=schema,
            )

    async def _ensure_sparse_idf_modifier(self) -> None:
        info = await self._qdrant.get_collection(self._collection)
        sparse_cfg = info.config.params.sparse_vectors or {}
        current = sparse_cfg.get("sparse")
        if current is None or current.modifier != models.Modifier.IDF:
            await self._qdrant.update_collection(
                collection_name=self._collection,
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )

    async def _ensure_collection(self) -> None:
        if self._collection_ready:
            return
        async with self._init_lock:
            if self._collection_ready:
                return
            exists = await self._qdrant.collection_exists(self._collection)
            if not exists:
                await self._qdrant.create_collection(
                    collection_name=self._collection,
                    vectors_config={
                        "dense": models.VectorParams(
                            size=self._embedder.dimensions,
                            distance=models.Distance.COSINE,
                        )
                    },
                    sparse_vectors_config={
                        "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
                    },
                )
            else:
                await self._ensure_sparse_idf_modifier()
            await self._ensure_payload_indexes()
            await self._ensure_alias()
            self._collection_ready = True

    async def ensure_ready(self) -> None:
        """Eagerly verify/create the target collection and alias before serving traffic."""
        await self._ensure_collection()

    async def upsert(self, doc: KnowledgeDocumentInput) -> int:
        chunks = list(doc.chunks) if doc.chunks else chunk_text(doc.content)
        if not chunks:
            raise ValueError("KnowledgeDocumentInput must provide non-empty content or chunks")

        await self._ensure_collection()
        dense_vectors = await self._embedder.embed_documents([c.content for c in chunks])
        ingestion_version = uuid.uuid4().hex
        recorded_at = datetime.now(UTC).isoformat()
        doc_valid_from = str(
            doc.metadata.get("valid_from") or doc.metadata.get("effective_at") or recorded_at
        )
        points: list[models.PointStruct] = []
        for chunk, dense_vec in zip(chunks, dense_vectors, strict=True):
            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{doc.space_id}:{doc.source_type}:{doc.source_id}:{chunk.chunk_index}",
                )
            )
            sparse_vec = compute_sparse_vector(chunk.content)
            merged_meta = {**doc.metadata, **chunk.metadata}
            bi_temporal = {
                "valid_from": str(
                    merged_meta.get("valid_from")
                    or merged_meta.get("effective_at")
                    or doc_valid_from
                ),
                "valid_to": merged_meta.get("valid_to"),
                "recorded_at": recorded_at,
                "lifecycle_status": str(merged_meta.get("lifecycle_status") or "active").lower(),
                "supersedes_source_id": merged_meta.get("supersedes_source_id"),
            }
            payload = {
                "space_id": doc.space_id,
                "source_type": doc.source_type,
                "source_id": doc.source_id,
                "ingestion_version": ingestion_version,
                "source_revision": merged_meta.get("source_revision"),
                "content_hash": merged_meta.get("content_hash"),
                "title": doc.title,
                "url": doc.url,
                "page": chunk.page,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                **bi_temporal,
                "metadata": {**merged_meta, **bi_temporal},
            }
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={"dense": dense_vec, "sparse": sparse_vec},
                    payload=payload,
                )
            )

        for start in range(0, len(points), _UPSERT_BATCH_SIZE):
            await self._qdrant.upsert(
                collection_name=self._target,
                points=points[start : start + _UPSERT_BATCH_SIZE],
            )
        await self._qdrant.delete(
            collection_name=self._target,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="space_id",
                            match=models.MatchValue(value=doc.space_id),
                        ),
                        models.FieldCondition(
                            key="source_type",
                            match=models.MatchValue(value=doc.source_type),
                        ),
                        models.FieldCondition(
                            key="source_id",
                            match=models.MatchValue(value=doc.source_id),
                        ),
                    ],
                    must_not=[
                        models.FieldCondition(
                            key="ingestion_version",
                            match=models.MatchValue(value=ingestion_version),
                        )
                    ],
                )
            ),
        )
        superseded_ids = _extract_superseded_ids(doc)
        if superseded_ids:
            await self._qdrant.set_payload(
                collection_name=self._target,
                payload={
                    "lifecycle_status": "superseded",
                    "valid_to": doc_valid_from,
                },
                points=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="space_id",
                            match=models.MatchValue(value=doc.space_id),
                        ),
                        models.FieldCondition(
                            key="source_id",
                            match=models.MatchAny(any=superseded_ids),
                        ),
                    ]
                ),
            )
        return len(points)

    async def has_source(self, *, space_id: str, source_id: str) -> bool:
        """Return True when at least one chunk exists for `source_id` in `space_id`."""
        await self._ensure_collection()
        res = await self._qdrant.count(
            collection_name=self._target,
            count_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="space_id",
                        match=models.MatchValue(value=space_id),
                    ),
                    models.FieldCondition(
                        key="source_id",
                        match=models.MatchValue(value=source_id),
                    ),
                ]
            ),
            exact=False,
        )
        return res.count > 0

    async def has_source_snapshot(
        self,
        *,
        space_id: str,
        source_id: str,
        source_revision: str | None = None,
        content_hash: str | None = None,
    ) -> bool:
        """Return whether an indexed source matches the requested immutable snapshot."""
        if not source_revision and not content_hash:
            return await self.has_source(space_id=space_id, source_id=source_id)
        return await has_source_snapshot(
            self._qdrant,
            collection_name=self._target,
            ensure_collection=self._ensure_collection,
            space_id=space_id,
            source_id=source_id,
            source_revision=source_revision,
            content_hash=content_hash,
        )

    async def search(
        self,
        *,
        space_id: str,
        query: str,
        limit: int = 5,
        source_types: Sequence[str] = (),
        source_ids: Sequence[str] = (),
    ) -> list[KnowledgeHit]:
        await self._ensure_collection()
        q_filter = build_space_filter(
            space_id=space_id,
            source_types=source_types,
            source_ids=source_ids,
        )
        dense_query = await self._embedder.embed_query(query)
        points = await run_hybrid_query(
            self._qdrant,
            collection_name=self._target,
            dense_query=dense_query,
            query_text=query,
            query_filter=q_filter,
            limit=limit,
        )
        return [
            self._payload_to_hit(point.payload or {}, score=float(point.score))
            for point in points
        ]

    @staticmethod
    def _payload_to_hit(payload: Mapping[str, Any], *, score: float) -> KnowledgeHit:
        raw_meta = payload.get("metadata")
        hit_meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        for field_name in (
            *_BI_TEMPORAL_FIELDS,
            "ingestion_version",
            "source_revision",
            "content_hash",
        ):
            if field_name in payload:
                hit_meta[field_name] = payload[field_name]
        raw_page = payload.get("page")
        page = (
            int(raw_page) if isinstance(raw_page, int) and not isinstance(raw_page, bool) else None
        )
        raw_url = payload.get("url")
        url = str(raw_url) if isinstance(raw_url, str) else None
        return KnowledgeHit(
            source_id=str(payload.get("source_id", "")),
            source_type=str(payload.get("source_type", "")),
            title=str(payload.get("title", "")),
            content=str(payload.get("content", "")),
            score=score,
            chunk_index=int(payload.get("chunk_index", 0)),
            page=page,
            url=url,
            metadata=hit_meta,
        )

    async def fetch_neighbor_chunks(
        self,
        *,
        space_id: str,
        requests: Sequence[tuple[str, str, tuple[int, ...]]],
    ) -> list[KnowledgeHit]:
        """Fetch requested `(source_type, source_id, chunk_indices)` neighbor chunks in one roundtrip."""
        clean_space = space_id.strip()
        if not clean_space or not requests:
            return []

        grouped: dict[tuple[str, str], set[int]] = {}
        for source_type, source_id, indices in requests:
            st = source_type.strip()
            sid = source_id.strip()
            valid = [idx for idx in indices if idx >= 0]
            if st and sid and valid:
                grouped.setdefault((st, sid), set()).update(valid)
        if not grouped:
            return []

        await self._ensure_collection()
        should_clauses: list[models.Condition] = [
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="source_type",
                        match=models.MatchValue(value=st),
                    ),
                    models.FieldCondition(
                        key="source_id",
                        match=models.MatchValue(value=sid),
                    ),
                    models.FieldCondition(
                        key="chunk_index",
                        match=models.MatchAny(any=sorted(idx_set)),
                    ),
                ]
            )
            for (st, sid), idx_set in grouped.items()
        ]
        total_requested = sum(len(v) for v in grouped.values())
        records, _ = await self._qdrant.scroll(
            collection_name=self._target,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="space_id",
                        match=models.MatchValue(value=clean_space),
                    )
                ],
                should=should_clauses,
            ),
            limit=max(1, min(total_requested + 4, 128)),
            with_payload=True,
            with_vectors=False,
        )
        hits = [self._payload_to_hit(rec.payload or {}, score=0.0) for rec in records]
        hits.sort(key=lambda h: (h.source_type, h.source_id, h.chunk_index))
        return hits

    async def fetch_source_chunks(
        self,
        *,
        space_id: str,
        source_ids: Sequence[str],
        max_chunks: int = 128,
    ) -> list[KnowledgeHit]:
        """Fetch indexed chunks for `source_ids` inside `space_id` ordered by `(source_id, chunk_index)`."""
        clean_space = space_id.strip()
        clean_sources = tuple(dict.fromkeys(s.strip() for s in source_ids if s.strip()))
        if not clean_space or not clean_sources or max_chunks <= 0:
            return []

        await self._ensure_collection()
        per_source_limit = max(1, min(max_chunks, 128))

        async def _scroll_one(sid: str) -> list[KnowledgeHit]:
            records, _ = await self._qdrant.scroll(
                collection_name=self._target,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="space_id",
                            match=models.MatchValue(value=clean_space),
                        ),
                        models.FieldCondition(
                            key="source_id",
                            match=models.MatchValue(value=sid),
                        ),
                        models.FieldCondition(
                            key="chunk_index",
                            range=models.Range(gte=0, lt=per_source_limit),
                        ),
                    ]
                ),
                limit=per_source_limit + 4,
                with_payload=True,
                with_vectors=False,
            )
            return [self._payload_to_hit(rec.payload or {}, score=0.0) for rec in records]

        batches = await asyncio.gather(*(_scroll_one(sid) for sid in clean_sources))
        source_rank = {sid: idx for idx, sid in enumerate(clean_sources)}
        combined = [hit for batch in batches for hit in batch]
        combined.sort(
            key=lambda h: (source_rank.get(h.source_id, len(clean_sources)), h.chunk_index)
        )
        return combined

    async def delete_source(self, *, space_id: str, source_type: str, source_id: str) -> bool:
        await self._ensure_collection()
        await self._qdrant.delete(
            collection_name=self._target,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="space_id",
                            match=models.MatchValue(value=space_id),
                        ),
                        models.FieldCondition(
                            key="source_type",
                            match=models.MatchValue(value=source_type),
                        ),
                        models.FieldCondition(
                            key="source_id",
                            match=models.MatchValue(value=source_id),
                        ),
                    ]
                )
            ),
            wait=True,
        )
        return True

    async def delete_space(self, *, space_id: str) -> bool:
        await self._ensure_collection()
        space_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="space_id",
                    match=models.MatchValue(value=space_id),
                )
            ]
        )
        await self._qdrant.delete(
            collection_name=self._target,
            points_selector=models.FilterSelector(filter=space_filter),
            wait=True,
        )
        # Local Qdrant in-memory mode can retain points under single-field FilterSelector;
        # sweep any remaining point IDs explicitly.
        while True:
            points, _ = await self._qdrant.scroll(
                collection_name=self._target,
                scroll_filter=space_filter,
                limit=256,
                with_payload=False,
                with_vectors=False,
            )
            if not points:
                break
            await self._qdrant.delete(
                collection_name=self._target,
                points_selector=models.PointIdsList(points=[p.id for p in points]),
                wait=True,
            )
        return True


@asynccontextmanager
async def create_knowledge_store(
    embedding_cfg: EmbeddingConfig,
    llm_cfg: LLMConfig,
    qdrant_client: AsyncQdrantClient | None,
    *,
    embedder: Embedder | None = None,
    allow_remote_embeddings: bool = True,
) -> AsyncIterator[KnowledgeStore]:
    """Yield a QdrantKnowledgeStore backed by remote Qdrant or local in-memory Qdrant."""
    active_embedder = embedder or build_embedder(
        embedding_cfg,
        llm_cfg,
        allow_remote=allow_remote_embeddings,
    )
    if qdrant_client is not None:
        yield QdrantKnowledgeStore(
            qdrant_client,
            active_embedder,
            collection_name=embedding_cfg.collection_name,
            collection_alias=embedding_cfg.collection_alias,
        )
        return

    local_client = AsyncQdrantClient(location=":memory:")
    try:
        yield QdrantKnowledgeStore(
            local_client,
            active_embedder,
            collection_name=embedding_cfg.collection_name,
            collection_alias=embedding_cfg.collection_alias,
        )
    finally:
        await local_client.close()
