"""Local compensation transport for AI knowledge mutations."""

from __future__ import annotations

from collections.abc import Mapping
from urllib.parse import parse_qs, unquote, urlsplit

from ai.api.kernel.container import RuntimeContainerPort
from ai.shared.contracts.identity.space import validate_canonical_space_id
from ai.shared.contracts.knowledge import KnowledgeStore
from ai.shared.contracts.knowledge_ports import RetrievalCacheControl
from ai.shared.resilience.corpus import bump_corpus_version
from ai.shared.resilience.mutations import MutationRevertError


class KnowledgeCompensationTransport:
    """Apply RAG source deletion against the local AI knowledge store.

    RAG vectors are owned by the AI service. Replaying their inverse through the
    backend gateway would silently target the wrong service, so the compensation
    path uses the same store and cache invalidation boundary as the knowledge API.
    """

    def __init__(self, container: RuntimeContainerPort) -> None:
        self._store: KnowledgeStore = container.knowledge_store
        self._retrieval = container.retrieval_engine
        self._cache = container.cache_redis_client or container.redis_client

    async def request(
        self,
        method: str,
        path: str,
        *,
        json_body: object | None = None,
    ) -> Mapping[str, object]:
        del json_body
        if method.upper() != "DELETE":
            raise MutationRevertError(405, "RAG compensation only supports DELETE")

        parsed = urlsplit(path)
        parts = [unquote(part) for part in parsed.path.split("/") if part]
        if len(parts) < 5 or parts[-3] != "knowledge":
            raise MutationRevertError(400, f"Invalid RAG compensation path: {path}")
        source_type, source_id = parts[-2:]
        space_values = parse_qs(parsed.query).get("space_id", [])
        try:
            space_id = validate_canonical_space_id(space_values[0]) if space_values else ""
        except ValueError as exc:
            raise MutationRevertError(400, "RAG compensation requires a canonical space_id") from exc
        if not source_type or not source_id or not space_id:
            raise MutationRevertError(400, "RAG compensation requires source and space identifiers")

        deleted = await self._store.delete_source(
            space_id=space_id,
            source_type=source_type,
            source_id=source_id,
        )
        if deleted:
            await bump_corpus_version(self._cache, space_id)
            if isinstance(self._retrieval, RetrievalCacheControl):
                await self._retrieval.invalidate_source(space_id, source_id)
        return {
            "space_id": space_id,
            "source_type": source_type,
            "source_id": source_id,
            "deleted": deleted,
        }


__all__ = ["KnowledgeCompensationTransport"]
