"""End-to-end verification of the generated zero-dependency `flux_exp.py` client SDK."""

from __future__ import annotations

import importlib.util
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any


def _extract_python_sdk_source() -> str:
    repo_root = Path(__file__).resolve().parents[4]
    ts_bundle = (
        repo_root
        / "backend"
        / "src"
        / "modules"
        / "experiments"
        / "ingestion"
        / "domain"
        / "sdk-bundle.domain.ts"
    ).read_text(encoding="utf-8")
    match = re.search(
        r"export function buildPythonFluxSdkSource.*?return `(.*?)`;\n\}",
        ts_bundle,
        re.DOTALL,
    )
    assert match is not None, "Could not locate Python SDK template in sdk-bundle.domain.ts"
    raw = match.group(1)
    return raw.replace("${defaultApiBaseUrl}", "http://127.0.0.1:0").replace("\\\\n", "\\n")


def _load_sdk_module(tmp_path: Path) -> ModuleType:
    sdk_file = tmp_path / "flux_exp.py"
    sdk_file.write_text(_extract_python_sdk_source(), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("flux_exp_test_mod", sdk_file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_flux_exp_sdk_offline_spool_replay_asha_prune_and_instant_cas(tmp_path: Path) -> None:
    sdk = _load_sdk_module(tmp_path)
    state: dict[str, Any] = {
        "fail_batches": True,
        "batches": [],
        "finishes": [],
        "presigns": [],
    }

    class _MockFluxHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            del fmt, args

        def _send(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps({"success": True, "data": body}).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            if self.path.endswith("/sweeps/sw-1/ask"):
                self._send(
                    201,
                    {
                        "trialNumber": 1,
                        "runId": "run-sdk-1",
                        "runName": "tpe-trial-001",
                        "hyperparameters": {"lr": 0.0002},
                    },
                )
                return
            if self.path.endswith("/runs/run-sdk-1/batch"):
                if state["fail_batches"]:
                    self.send_response(503)
                    self.end_headers()
                    return
                state["batches"].append(body)
                self._send(201, {"metricsLogged": len(body.get("metrics") or []), "shouldPrune": True})
                return
            if self.path.endswith("/artifacts/presign"):
                state["presigns"].append(body)
                self._send(
                    201,
                    {
                        "deduplicated": True,
                        "mode": "instant_cas",
                        "artifact": {"id": "art-cas-1", "sha256": body.get("sha256")},
                    },
                )
                return
            self._send(200, {"alive": True})

        def do_PATCH(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            state["finishes"].append(body)
            self._send(200, {"id": "run-sdk-1", **body})

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockFluxHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        spool_dir = tmp_path / "spool"
        ckpt_file = tmp_path / "weights.bin"
        ckpt_file.write_bytes(b"deterministic-checkpoint-bytes")

        with sdk.ask_sweep(
            "sw-1",
            token="flx_exp_unit_token",
            base_url=f"http://127.0.0.1:{port}",
            spool_dir=spool_dir,
            flush_interval=60.0,
        ) as run:
            assert run.hyperparameters == {"lr": 0.0002}
            run.log({"f1": 0.61}, step=5)
            run.log_text("Epoch 5 evaluated")

            # Server is returning 503 -> spool file MUST persist on disk without data loss
            run.flush(max_retries=0)
            spool_file = spool_dir / "run-sdk-1.jsonl"
            assert spool_file.exists()
            assert len(state["batches"]) == 0

            # Server recovers -> flush replays spooled JSONL and propagates ASHA shouldPrune=True
            state["fail_batches"] = False
            run.flush(max_retries=1)
            assert not spool_file.exists()
            assert len(state["batches"]) == 1
            assert run.should_prune is True

            # Pre-flight SHA-256 instant CAS deduplication (0 bytes uploaded)
            art_res = run.log_artifact(ckpt_file, kind="checkpoint", version="v1")
            assert art_res["deduplicated"] is True
            assert art_res["mode"] == "instant_cas"

        assert len(state["finishes"]) == 1
        assert state["finishes"][0]["status"] == "cancelled"
        assert state["finishes"][0]["exitReason"] == "pruned_asha"
    finally:
        server.shutdown()
        server.server_close()
