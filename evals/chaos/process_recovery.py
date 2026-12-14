"""Verify checkpoint recovery after an abrupt child-process termination."""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import os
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


def _loop_run(coro: Any) -> Any:
    return asyncio.run(
        coro, loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector())
    )


async def _child_write(dsn: str, thread_id: str) -> None:
    async with create_checkpointer(
        PostgresConfig(database_url=SecretStr(dsn), pg_setup_on_startup=True)
    ) as saver:
        graph = build_root_graph(
            llm=RunnableLambda(lambda _: AIMessage(content="process-persisted")),
            registry=AgentRegistry(),
            checkpointer=saver,
        )
        await graph.ainvoke(
            {"messages": [HumanMessage(content="persist before process death")]},
            config={"configurable": {"thread_id": thread_id}},
        )


async def _child_read(dsn: str, thread_id: str) -> dict[str, Any]:
    async with create_checkpointer(
        PostgresConfig(database_url=SecretStr(dsn), pg_setup_on_startup=True)
    ) as saver:
        graph = build_root_graph(
            llm=RunnableLambda(lambda _: AIMessage(content="must not rerun")),
            registry=AgentRegistry(),
            checkpointer=saver,
        )
        state = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        return {
            "message_count": len(state.values.get("messages") or ()),
            "final_response": str(state.values.get("final_response") or ""),
        }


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


def _writer_process(dsn: str, thread_id: str) -> None:
    _loop_run(_child_write(dsn, thread_id))
    os._exit(17)


def _reader_process(dsn: str, thread_id: str, result_queue: Any) -> None:
    result_queue.put(_loop_run(_child_read(dsn, thread_id)))


def run_process_recovery(admin_dsn: str) -> dict[str, Any]:
    database = f"ai_process_recovery_{secrets.token_hex(6)}"
    dsn = f"{admin_dsn.rsplit('/', 1)[0]}/{database}"
    thread_id = f"process-recovery-{secrets.token_hex(6)}"
    _create_database(admin_dsn, database)
    try:
        context = mp.get_context("spawn")
        writer = context.Process(target=_writer_process, args=(dsn, thread_id))
        writer.start()
        writer.join(timeout=90)
        if writer.is_alive():
            writer.terminate()
            writer.join(timeout=10)
        result_queue = context.Queue()
        reader = context.Process(target=_reader_process, args=(dsn, thread_id, result_queue))
        reader.start()
        reader.join(timeout=90)
        if reader.is_alive():
            reader.terminate()
            reader.join(timeout=10)
        recovered = result_queue.get(timeout=5) if reader.exitcode == 0 else {}
        result = {
            "case": "postgres_checkpoint_abrupt_process_recovery",
            "writer_exit_code": writer.exitcode,
            "reader_exit_code": reader.exitcode,
            "recovered": recovered,
            "gate": "PASS"
            if writer.exitcode == 17
            and reader.exitcode == 0
            and recovered.get("message_count") == 2
            else "FAIL",
        }
        return result
    finally:
        _drop_database(admin_dsn, database)


def main() -> None:
    parser = argparse.ArgumentParser(description="Abrupt process checkpoint recovery smoke test")
    parser.add_argument("--admin-dsn")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if not args.admin_dsn:
        raise SystemExit("--admin-dsn is required")
    result = run_process_recovery(args.admin_dsn)
    rendered = json.dumps(result, indent=2) + "\n"
    print(rendered, end="")
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    if result["gate"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
