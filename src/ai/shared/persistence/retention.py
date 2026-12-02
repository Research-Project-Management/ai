"""Bounded PostgreSQL checkpoint retention pruner for LangGraph state tables."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_SELECT_EXPIRED_SQL = """
WITH ranked AS (
    SELECT
        thread_id,
        checkpoint_ns,
        checkpoint_id,
        ROW_NUMBER() OVER (
            PARTITION BY thread_id, checkpoint_ns
            ORDER BY (checkpoint->>'ts')::timestamptz DESC NULLS LAST
        ) AS rn
    FROM checkpoints
    WHERE (checkpoint->>'ts') IS NOT NULL
)
SELECT c.thread_id, c.checkpoint_ns, c.checkpoint_id
FROM ranked r
JOIN checkpoints c
  ON c.thread_id = r.thread_id
 AND c.checkpoint_ns = r.checkpoint_ns
 AND c.checkpoint_id = r.checkpoint_id
WHERE r.rn > 1
  AND (c.checkpoint->>'ts')::timestamptz < NOW() - make_interval(days => %s)
LIMIT %s
"""


async def prune_expired_checkpoints(
    database_url: str,
    *,
    retention_days: int = 30,
    batch_size: int = 500,
) -> int:
    """Delete up to `batch_size` expired non-latest LangGraph checkpoints safely under PgBouncer."""
    clean_url = database_url.strip()
    if not clean_url or retention_days < 1 or batch_size < 1:
        return 0

    from psycopg import AsyncConnection

    async with await AsyncConnection.connect(
        clean_url,
        autocommit=True,
        prepare_threshold=0,
    ) as conn:
        async with conn.cursor() as cur:
            await cur.execute("SELECT to_regclass('public.checkpoints')")
            reg_row = await cur.fetchone()
            if not reg_row or reg_row[0] is None:
                return 0

            await cur.execute(_SELECT_EXPIRED_SQL, (retention_days, batch_size))
            rows = await cur.fetchall()
            if not rows:
                return 0

            await cur.executemany(
                "DELETE FROM checkpoint_writes "
                "WHERE thread_id = %s AND checkpoint_ns = %s AND checkpoint_id = %s",
                rows,
            )
            await cur.executemany(
                "DELETE FROM checkpoints "
                "WHERE thread_id = %s AND checkpoint_ns = %s AND checkpoint_id = %s",
                rows,
            )
            logger.info(
                "Pruned %d expired LangGraph checkpoint(s) older than %d day(s)",
                len(rows),
                retention_days,
            )
            return len(rows)
