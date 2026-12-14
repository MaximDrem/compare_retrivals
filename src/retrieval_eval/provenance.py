from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import requests


class LLMScheduler:
    def __init__(self, max_in_flight: int = 3):
        if max_in_flight < 1:
            raise ValueError("max_in_flight must be positive")
        self.max_in_flight = max_in_flight
        self._semaphore = threading.BoundedSemaphore(max_in_flight)
        self._lock = threading.Lock()
        self._seen = set()
        self._active = set()
        self._started = 0
        self._completed = 0
        self._duplicate_rejections = 0
        self._max_observed = 0

    @contextmanager
    def slot(self, system: str, identity: dict):
        key = canonical_json_bytes({"system": system, "call_identity": identity})
        with self._lock:
            if key in self._seen:
                self._duplicate_rejections += 1
                raise ValueError(f"Duplicate LLM call identity for {system}")
            self._seen.add(key)
        self._semaphore.acquire()
        try:
            with self._lock:
                self._active.add(key)
                self._started += 1
                self._max_observed = max(self._max_observed, len(self._active))
            yield
        finally:
            with self._lock:
                self._active.remove(key)
                self._completed += 1
            self._semaphore.release()

    def map(self, function, values) -> list:
        values = list(values)
        if self.max_in_flight == 1 or len(values) <= 1:
            return [function(value) for value in values]
        with ThreadPoolExecutor(max_workers=self.max_in_flight) as executor:
            futures = [executor.submit(function, value) for value in values]
            return [future.result() for future in futures]

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "max_in_flight": self.max_in_flight,
                "max_observed_in_flight": self._max_observed,
                "started_calls": self._started,
                "completed_calls": self._completed,
                "active_calls": len(self._active),
                "unique_call_identities": len(self._seen),
                "duplicate_rejections": self._duplicate_rejections,
            }


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def start_call_record(
    system: str,
    identity: dict,
    request_payload: dict,
    base_seed: int = 0,
    reasoning_format: str = "deepseek",
) -> dict:
    effective_request = {
        "http_json": request_payload,
        "reasoning_format": reasoning_format,
    }
    return {
        "schema_version": 1,
        "system": system,
        "base_seed": base_seed,
        "call_identity": dict(identity),
        "effective_request": effective_request,
        "request_sha256": canonical_sha256(effective_request),
        "http_status": None,
        "raw_response": None,
        "response_sha256": None,
    }


def finish_call_record(record: dict, http_status: int, raw_response: dict) -> None:
    record["http_status"] = http_status
    record["raw_response"] = raw_response
    record["response_sha256"] = canonical_sha256(raw_response)


def _sanitize_server_args(args: list[str]) -> list[str]:
    sensitive = ("--api-key", "--api-key-file", "--token", "--password", "--secret")
    result = []
    redact_next = False
    for arg in args:
        if redact_next:
            result.append("<redacted>")
            redact_next = False
            continue
        if arg in sensitive:
            result.append(arg)
            redact_next = True
            continue
        if any(arg.startswith(flag + "=") for flag in sensitive):
            result.append(arg.split("=", 1)[0] + "=<redacted>")
            continue
        result.append(arg)
    return result


def _server_process(port: int) -> dict | None:
    try:
        completed = subprocess.run(
            ["ps", "-eo", "pid=,args="],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    for line in completed.stdout.splitlines():
        stripped = line.strip()
        if "llama-server" not in stripped or f"--port {port}" not in stripped:
            continue
        pid_text, _, command = stripped.partition(" ")
        try:
            args = shlex.split(command)
        except ValueError:
            continue
        if not args or Path(args[0]).name != "llama-server":
            continue
        return {"pid": int(pid_text), "argv": _sanitize_server_args(args)}
    return None


def capture_llama_runtime(endpoint: str) -> dict:
    parsed = urlsplit(endpoint)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    props_url = f"{parsed.scheme}://{parsed.netloc}/props"
    result = {
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "endpoint_origin": f"{parsed.scheme}://{parsed.netloc}",
        "server_process": _server_process(port),
        "effective_fields_not_exposed": [
            "threads",
            "threads_batch",
            "continuous_batching",
        ],
    }
    try:
        response = requests.get(props_url, timeout=2)
        response.raise_for_status()
        props = response.json()
    except Exception as error:
        result["capture_error"] = {"type": type(error).__name__, "message": str(error)}
        return result
    result["props"] = {
        name: props.get(name)
        for name in (
            "build_info",
            "total_slots",
            "model_alias",
            "model_ftype",
            "model_path",
            "modalities",
            "is_sleeping",
            "default_generation_settings",
        )
    }
    template = props.get("chat_template")
    result["chat_template_sha256"] = (
        hashlib.sha256(template.encode("utf-8")).hexdigest()
        if isinstance(template, str)
        else None
    )
    model_path = props.get("model_path")
    if isinstance(model_path, str) and Path(model_path).is_file():
        result["model_size_bytes"] = Path(model_path).stat().st_size
    return result
