from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import requests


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
