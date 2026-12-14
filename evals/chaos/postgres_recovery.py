"""Verify LangGraph checkpoint recovery across two Postgres saver lifecycles."""

from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import selectors
from pathlib import Path
from typing import Any

import psycopg
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from psycopg import sql
from pydantic import SecretStr

from ai.orchestrator.graph import build_root_graph
from ai.shared.config.database import PostgresConfig
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.persistence.checkpointer import create_checkpointer


async def _run_recovery(admin_dsn: str) -> dict[str, Any]:
    database = f"ai_recovery_{secrets.token_hex(6)}"
    db_dsn = f"{admin_dsn.rsplit('/', 1)[0]}/{database}"
    thread_id = f"recovery-thread-{secrets.token_hex(6)}"
    await asyncio.to_thread(_create_database, admin_dsn, database)
    cfg = PostgresConfig(
        database_url=SecretStr(db_dsn),
        pg_setup_on_startup=True,
    )
    run_config = {"configurable": {"thread_id": thread_id}}
    try:
        async with create_checkpointer(cfg) as saver:
            graph = build_root_graph(
                llm=RunnableLambda(lambda _: AIMessage(content="checkpointed")),
                registry=AgentRegistry(),
                checkpointer=saver,
            )
            await graph.ainvoke(
                {"messages": [HumanMessage(content="persist this checkpoint")]},
                config=run_config,
            )
            first = await graph.aget_state(run_config)
            first_response = str(first.values.get("final_response") or "")

        async with create_checkpointer(cfg) as saver:
            restarted_graph = build_root_graph(
                llm=RunnableLambda(lambda _: AIMessage(content="should not rerun")),
                registry=AgentRegistry(),
                checkpointer=saver,
            )
            recovered = await restarted_graph.aget_state(run_config)
            recovered_response = str(recovered.values.get("final_response") or "")

        result = {
            "case": "postgres_checkpoint_cross_lifecycle_recovery",
            "database": database,
            "first_response_present": bool(first_response),
            "recovered_response_present": bool(recovered_response),
            "message_count_after_restart": len(recovered.values.get("messages") or ()),
            "gate": "PASS"
            if first_response and recovered_response == first_response
            else "FAIL",
        }
        return result
    finally:
        await asyncio.to_thread(_drop_database, admin_dsn, database)


def _create_database(admin_dsn: str, database: str) -> None:
    with psycopg.connect(admin_dsn, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE DATABASE {} ").format(sql.Identifier(database)))


def _drop_database(admin_dsn: str, database: str) -> None:
    with psycopg.connect(admin_dsn, autocommit=True) as connection:
        connection.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = %s AND pid <> pg_backend_pid()",
            (database,),
        )
        connection.execute(sql.SQL("DROP DATABASE IF EXISTS {} ").format(sql.Identifier(database)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Postgres checkpoint recovery smoke test")
    parser.add_argument("--admin-dsn", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    result = asyncio.run(
        _run_recovery(args.admin_dsn),
        loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()),
    )
    rendered = json.dumps(result, indent=2) + "\n"
    print(rendered, end="")
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    if result["gate"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
