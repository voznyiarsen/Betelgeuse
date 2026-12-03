#!/usr/bin/env python3
"""ABC benchmark for Betelgeuse bel-server.

Runs fresh-server A/B/C style benchmarks with reproducible request settings,
captures per-request timings/output hashes, and writes incremental JSON results.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 2
DEFAULT_CONFIGS = [
    ("A", "Oracle enabled + conversation cache", True, None),
    ("B", "Oracle disabled + conversation cache", False, None),
    ("C", "Oracle enabled + no conversation cache", True, 0),
]
AGGREGATE_KEYS = [
    "decode_tok_s",
    "prefill_tok_s",
    "prompt_ms",
    "prompt_n",
    "cached_n",
    "predicted_ms",
    "predicted_n",
    "transition_ms",
    "external_wall_ms",
    "external_http_ms",
]


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr, flush=True)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_dumps(data: Any, *, indent: int | None = 2, sort_keys: bool = True) -> str:
    return json.dumps(data, indent=indent, sort_keys=sort_keys, ensure_ascii=False)


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json_dumps(data) + "\n", encoding="utf-8")
    tmp.replace(path)


def redact_cmd(cmd: list[str]) -> list[str]:
    redacted: list[str] = []
    hide_next = False
    for arg in cmd:
        if hide_next:
            redacted.append("<redacted>")
            hide_next = False
            continue
        redacted.append(arg)
        if arg == "--api-key":
            hide_next = True
    return redacted


def redact_env(env: dict[str, str | None]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for k, v in env.items():
        if any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
            out[k] = "<redacted>" if v else v
        else:
            out[k] = v
    return out


def parse_args() -> argparse.Namespace:
    env = os.environ
    work = Path(env.get("BETELGEUSE_BENCH_WORK", "/home/tsuchinoko/work"))
    repo = Path(env.get("BETELGEUSE_BENCH_REPO", str(work / "inference/betelgeuse")))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=work, help="Working directory (default: %(default)s)")
    parser.add_argument("--repo", type=Path, default=repo, help="Betelgeuse repo (default: %(default)s)")
    parser.add_argument("--bin", type=Path, default=Path(env.get("BETELGEUSE_BENCH_BIN", str(repo / "build/bin/bel-server"))))
    parser.add_argument("--lib", type=Path, default=Path(env.get("BETELGEUSE_BENCH_LIB", str(repo / "build/bin"))))
    parser.add_argument("--base-preset", type=Path, default=Path(env.get("BETELGEUSE_BENCH_PRESET", str(work / "models.ini"))))
    parser.add_argument("--prompts", type=Path, default=Path(env.get("BETELGEUSE_BENCH_PROMPTS", str(work / "benchmark-prompts"))))
    parser.add_argument("--scratch", type=Path, default=Path(env.get("BETELGEUSE_BENCH_SCRATCH", "/mnt/scratch/junk")))
    parser.add_argument("--output", type=Path, default=Path(env.get("BETELGEUSE_BENCH_OUTPUT", str(work / "betelgeuse-abc-benchmark.json"))))
    parser.add_argument("--model", default=env.get("BETELGEUSE_BENCH_MODEL", "Inkling-2-Mini-Uncensored-131k"))
    parser.add_argument("--oracle-coda", type=Path, default=Path(env.get("INK2_ORACLE_CODA", str(work / "best_coda_tap01_i8.bin"))))
    parser.add_argument("--oracle-pre", type=Path, default=Path(env.get("INK2_ORACLE_PRE", str(work / "best_pre_tap6_i8.bin"))))
    parser.add_argument("--oracle-tau", default=env.get("INK2_ORACLE_TAU", "0.22"))
    parser.add_argument("--api-key", default=env.get("BETELGEUSE_BENCH_API_KEY", "keylogthekeytolog"), help="API key; prefer env BETELGEUSE_BENCH_API_KEY")
    parser.add_argument("--max-tokens", type=int, default=int(env.get("BETELGEUSE_BENCH_MAX_TOKENS", "128")))
    parser.add_argument("--seed", type=int, default=int(env.get("BETELGEUSE_BENCH_SEED", "12345")))
    parser.add_argument("--cache-ram-mib", type=int, default=int(env.get("BETELGEUSE_BENCH_CACHE_RAM_MIB", "4096")))
    parser.add_argument("--prompt-count", type=int, default=int(env.get("BETELGEUSE_BENCH_PROMPT_COUNT", "3")), help="Number of prompts: 1.md..N.md")
    parser.add_argument("--runs", type=int, default=1, help="Runs per config (default: 1)")
    parser.add_argument("--warmup", type=int, default=0, help="Warmup requests per run, excluded from results (default: 0)")
    parser.add_argument("--timeout", type=float, default=1200.0, help="HTTP timeout seconds")
    parser.add_argument("--ready-timeout", type=float, default=180.0, help="Server readiness timeout seconds")
    parser.add_argument("--configs", default="A,B,C", help="Comma-separated config labels to run")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-redact-secrets", action="store_true", help="Store raw API key in output (unsafe)")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print plan without running benchmarks")
    parser.add_argument("--no-incremental-save", action="store_true", help="Only write final JSON output")
    return parser.parse_args()


def selected_configs(args: argparse.Namespace) -> list[dict[str, Any]]:
    wanted = [c.strip().upper() for c in args.configs.split(",") if c.strip()]
    by_label = {label: {"label": label, "title": title, "oracle": oracle, "cache_ram_mib": args.cache_ram_mib if cache_ram is None else cache_ram} for label, title, oracle, cache_ram in DEFAULT_CONFIGS}
    configs = []
    for label in wanted:
        if label not in by_label:
            raise SystemExit(f"unknown config {label!r}; known: {', '.join(by_label)}")
        configs.append(by_label[label])
    if not configs:
        raise SystemExit("no configs selected")
    return configs


def prompt_files(args: argparse.Namespace) -> list[Path]:
    if args.prompt_count < 1:
        raise SystemExit("--prompt-count must be >= 1")
    return [args.prompts / f"{i}.md" for i in range(1, args.prompt_count + 1)]


def preflight(args: argparse.Namespace, configs: list[dict[str, Any]], prompts: list[Path]) -> None:
    errors: list[str] = []
    if not args.bin.exists():
        errors.append(f"missing binary: {args.bin}")
    elif not os.access(args.bin, os.X_OK):
        errors.append(f"binary not executable: {args.bin}")
    if not args.base_preset.exists():
        errors.append(f"missing base preset: {args.base_preset}")
    if not args.prompts.exists():
        errors.append(f"missing prompts dir: {args.prompts}")
    for p in prompts:
        if not p.exists():
            errors.append(f"missing prompt file: {p}")
    for cfg in configs:
        if cfg["oracle"]:
            if not args.oracle_coda.exists():
                errors.append(f"missing oracle coda for {cfg['label']}: {args.oracle_coda}")
            if not args.oracle_pre.exists():
                errors.append(f"missing oracle pre for {cfg['label']}: {args.oracle_pre}")
    if args.runs < 1:
        errors.append("--runs must be >= 1")
    if args.warmup < 0:
        errors.append("--warmup must be >= 0")
    if args.max_tokens < 1:
        errors.append("--max-tokens must be >= 1")
    try:
        args.scratch.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        errors.append(f"cannot create scratch dir {args.scratch}: {exc}")
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        errors.append(f"cannot create output dir {args.output.parent}: {exc}")
    if errors:
        raise SystemExit("preflight failed:\n- " + "\n- ".join(errors))


def git_info(repo: Path) -> dict[str, Any]:
    def run_git(*git_args: str) -> str | None:
        try:
            cp = subprocess.run(["git", "-C", str(repo), *git_args], capture_output=True, text=True, check=False, timeout=10)
        except Exception:
            return None
        if cp.returncode != 0:
            return None
        return cp.stdout.strip()

    head = run_git("rev-parse", "HEAD")
    dirty = run_git("status", "--porcelain")
    describe = run_git("describe", "--always", "--dirty", "--tags")
    return {
        "repo": str(repo),
        "head": head,
        "describe": describe,
        "dirty": bool(dirty) if dirty is not None else None,
    }


def host_info() -> dict[str, Any]:
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "machine": platform.machine(),
        "pid": os.getpid(),
    }


def request_json(url: str, *, payload: Any = None, method: str | None = None, timeout: float = 1200.0, api_key: str) -> tuple[Any, float, int | None]:
    data = None if payload is None else json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method or ("POST" if data is not None else "GET"))
    req.add_header("Authorization", f"Bearer {api_key}")
    req.add_header("Accept", "application/json")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    started = time.perf_counter()
    status: int | None = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", None)
            body = resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read()
        detail = body.decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} {url}: {detail[:2000]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"request failed {url}: {exc}") from exc
    elapsed = time.perf_counter() - started
    if not body:
        return None, elapsed, status
    try:
        return json.loads(body), elapsed, status
    except json.JSONDecodeError as exc:
        detail = body.decode("utf-8", errors="replace")
        raise RuntimeError(f"invalid JSON from {url}: {exc}; body={detail[:500]}") from exc


def tail_text(path: Path, max_bytes: int = 8000) -> str | None:
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes), os.SEEK_SET)
            data = f.read()
    except Exception:
        return None
    return data.decode("utf-8", errors="replace")


def wait_ready(base: str, proc: subprocess.Popen[bytes], *, timeout: float, api_key: str, log_path: Path) -> None:
    deadline = time.perf_counter() + timeout
    last_error: Exception | None = None
    while time.perf_counter() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = tail_text(log_path)
            raise RuntimeError(f"server exited early rc={rc}; log_tail:\n{tail}")
        try:
            request_json(base + "/health", timeout=3, api_key=api_key)
            return
        except Exception as exc:
            last_error = exc
            time.sleep(0.25)
    tail = tail_text(log_path)
    raise RuntimeError(f"server not ready after {timeout}s: {last_error}; log_tail:\n{tail}")


def free_port(host: str) -> int:
    with socket.socket() as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def make_preset(*, base_preset: Path, scratch: Path, label: str, model_section: str, cache_ram_mib: int) -> Path:
    src = base_preset.read_text(encoding="utf-8")
    out: list[str] = []
    in_target = False
    inserted = False
    found_target = False
    for line in src.splitlines(True):
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if in_target and not inserted:
                out.append(f"cache-ram = {cache_ram_mib}\n")
                inserted = True
            in_target = stripped == model_section
            found_target = found_target or in_target
        if in_target and stripped.lower().startswith("cache-ram"):
            if not inserted:
                out.append(f"cache-ram = {cache_ram_mib}\n")
                inserted = True
            continue
        out.append(line)
    if in_target and not inserted:
        out.append(f"cache-ram = {cache_ram_mib}\n")
    if not found_target:
        raise RuntimeError(f"missing {model_section} in {base_preset}")
    path = scratch / f"betelgeuse-bench-{label}-{os.getpid()}-{int(time.time()*1000)}.ini"
    path.write_text("".join(out), encoding="utf-8")
    return path


def finite_numbers(values: list[Any]) -> list[float]:
    out: list[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        f = float(v)
        if math.isfinite(f):
            out.append(f)
    return out


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "n": len(records),
        "ttft_ms_per_request": [r.get("ttft_ms") for r in records],
        "transition_ms_per_request": [r.get("transition_ms") for r in records],
    }
    for key in AGGREGATE_KEYS:
        vals = finite_numbers([r.get(key) for r in records])
        missing = len(records) - len(vals)
        result[key] = {
            "mean": statistics.fmean(vals) if vals else None,
            "sample_stdev": statistics.stdev(vals) if len(vals) > 1 else (0.0 if vals else None),
            "min": min(vals) if vals else None,
            "max": max(vals) if vals else None,
            "count": len(vals),
            "missing": missing,
        }

    def sum_valid(key: str) -> float:
        return sum(finite_numbers([r.get(key) for r in records]))

    prompt_ms = sum_valid("prompt_ms")
    predicted_ms = sum_valid("predicted_ms")
    prompt_n = sum_valid("prompt_n")
    predicted_n = sum_valid("predicted_n")
    result["sum_prompt_n"] = prompt_n
    result["sum_cached_n"] = sum_valid("cached_n")
    result["sum_predicted_n"] = predicted_n
    result["sum_server_prompt_ms"] = prompt_ms
    result["sum_server_predicted_ms"] = predicted_ms
    result["sum_server_transition_ms"] = sum_valid("transition_ms")
    result["effective_prefill_tok_s_total"] = prompt_n / (prompt_ms / 1000.0) if prompt_ms > 0 else None
    result["effective_decode_tok_s_total"] = predicted_n / (predicted_ms / 1000.0) if predicted_ms > 0 else None
    return result


def validate_record(record: dict[str, Any], *, max_tokens: int, ignore_eos: bool) -> list[str]:
    warnings: list[str] = []
    if ignore_eos and record.get("predicted_n") != max_tokens:
        warnings.append(f"request {record.get('request_index')}: predicted_n={record.get('predicted_n')} != max_tokens={max_tokens}")
    for key in ("ttft_ms", "prompt_ms", "predicted_ms", "prompt_n", "predicted_n"):
        if record.get(key) is None:
            warnings.append(f"request {record.get('request_index')}: missing {key}")
    return warnings


def build_payload(*, args: argparse.Namespace, messages: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "model": args.model,
        "messages": copy.deepcopy(messages),
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "seed": args.seed,
        "top_p": 1,
        "top_k": 0,
        "min_p": 0,
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "repeat_penalty": 1,
        "ignore_eos": True,
        "cache_prompt": True,
        "stream": False,
    }


def run_single_request(*, base: str, args: argparse.Namespace, messages: list[dict[str, Any]], prompt: str, index: int, prompt_file: Path) -> dict[str, Any]:
    payload = build_payload(args=args, messages=messages)
    req_started = time.perf_counter()
    response, external_http_s, status = request_json(base + "/v1/chat/completions", payload=payload, timeout=args.timeout, api_key=args.api_key)
    external_wall_s = time.perf_counter() - req_started
    if not isinstance(response, dict):
        raise RuntimeError(f"unexpected response type for request {index}: {type(response).__name__}")
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError(f"missing choices for request {index}")
    choice = choices[0] if isinstance(choices[0], dict) else {}
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    timings = response.get("timings") if isinstance(response.get("timings"), dict) else {}
    usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
    content = message.get("content") if isinstance(message.get("content"), str) else ""
    reasoning = message.get("reasoning_content") if isinstance(message.get("reasoning_content"), str) else ""
    canonical = json.dumps({"content": content, "reasoning_content": reasoning, "finish_reason": choice.get("finish_reason")}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    record = {
        "request_index": index,
        "prompt_file": prompt_file.name,
        "prompt_sha256": sha256_bytes(prompt.encode("utf-8")),
        "ttft_ms": timings.get("ttft_ms"),
        "decode_tok_s": timings.get("predicted_per_second"),
        "prefill_tok_s": timings.get("prompt_per_second"),
        "prompt_ms": timings.get("prompt_ms"),
        "prompt_n": timings.get("prompt_n"),
        "cached_n": timings.get("cache_n"),
        "predicted_ms": timings.get("predicted_ms"),
        "predicted_n": timings.get("predicted_n"),
        "transition_ms": timings.get("transition_ms"),
        "external_wall_ms": external_wall_s * 1000.0,
        "external_http_ms": external_http_s * 1000.0,
        "http_status": status,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens_reported": usage.get("prompt_tokens"),
        "completion_tokens_reported": usage.get("completion_tokens"),
        "output_sha256": sha256_bytes(canonical.encode("utf-8")),
        "content_sha256": sha256_bytes(content.encode("utf-8")),
        "reasoning_sha256": sha256_bytes(reasoning.encode("utf-8")),
        "content": content,
        "reasoning_content": reasoning,
        "raw_timings": timings,
    }
    record["warnings"] = validate_record(record, max_tokens=args.max_tokens, ignore_eos=True)
    assistant: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        assistant["reasoning_content"] = reasoning
    return {"record": record, "assistant": assistant}


def start_server(*, args: argparse.Namespace, cfg: dict[str, Any], preset: Path, port: int, log_path: Path) -> tuple[subprocess.Popen[bytes], list[str], dict[str, str | None]]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(args.lib) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["INK2_ORACLE"] = "1" if cfg["oracle"] else "0"
    env["INK2_ORACLE_CODA"] = str(args.oracle_coda)
    env["INK2_ORACLE_PRE"] = str(args.oracle_pre)
    env["INK2_ORACLE_TAU"] = str(args.oracle_tau)
    for k in ["INK2_ALLOW_TUNING_OVERRIDE", "INK2_SPEC_DRAFT_N_MAX", "INK2_SPEC_FORCE", "INK2_SPEC_DIAG", "INK2_ROUTE_PROFILE", "INK2_SPLIT_FETCH"]:
        env.pop(k, None)
    cmd = [
        str(args.bin), "--host", args.host, "--port", str(port),
        "--models-preset", str(preset), "--models-max", "1", "--models-autoload",
        "--api-key", args.api_key, "--cors-origins", "localhost",
        "--reasoning-preserve", "--kv-unified",
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("wb")
    proc = subprocess.Popen(cmd, cwd=str(args.work), env=env, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
    # Attach log file handle for caller cleanup.
    proc._bench_log_file = log_file  # type: ignore[attr-defined]
    return proc, cmd, env


def stop_server(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
            except ProcessLookupError:
                pass
    finally:
        log_file = getattr(proc, "_bench_log_file", None)
        if log_file is not None:
            try:
                log_file.close()
            except Exception:
                pass


def run_config_once(*, args: argparse.Namespace, cfg: dict[str, Any], prompts: list[Path], run_index: int) -> dict[str, Any]:
    label = cfg["label"]
    run_label = f"{label}-r{run_index}" if args.runs > 1 else label
    preset = make_preset(base_preset=args.base_preset, scratch=args.scratch, label=run_label, model_section=f"[{args.model}]", cache_ram_mib=int(cfg["cache_ram_mib"]))
    log_path = args.scratch / f"betelgeuse-bench-{run_label}-server.log"
    last_exc: Exception | None = None
    for attempt in range(3):
        port = free_port(args.host)
        base = f"http://{args.host}:{port}"
        proc: subprocess.Popen[bytes] | None = None
        try:
            proc, cmd, env = start_server(args=args, cfg=cfg, preset=preset, port=port, log_path=log_path)
            startup_started = time.perf_counter()
            wait_ready(base, proc, timeout=args.ready_timeout, api_key=args.api_key, log_path=log_path)
            _, load_elapsed, _ = request_json(base + "/models/load", payload={"model": args.model}, timeout=args.timeout, api_key=args.api_key)
            startup_s = time.perf_counter() - startup_started

            prompt_texts = [(p, p.read_text(encoding="utf-8")) for p in prompts]
            messages: list[dict[str, Any]] = []
            warmup_records: list[dict[str, Any]] = []
            records: list[dict[str, Any]] = []

            # Warmup uses first prompt repeatedly without entering measured session.
            for i in range(args.warmup):
                warm_messages = [{"role": "user", "content": prompt_texts[0][1]}]
                warm = run_single_request(base=base, args=args, messages=warm_messages, prompt=prompt_texts[0][1], index=i + 1, prompt_file=prompt_texts[0][0])
                warmup_records.append(warm["record"])

            session_started = time.perf_counter()
            for index, (prompt_path, prompt_text) in enumerate(prompt_texts, 1):
                messages.append({"role": "user", "content": prompt_text})
                result = run_single_request(base=base, args=args, messages=messages, prompt=prompt_text, index=index, prompt_file=prompt_path)
                records.append(result["record"])
                messages.append(result["assistant"])
            session_wall_s = time.perf_counter() - session_started

            cmd_saved = cmd if args.no_redact_secrets else redact_cmd(cmd)
            env_keys = ["INK2_ORACLE", "INK2_ORACLE_CODA", "INK2_ORACLE_PRE", "INK2_ORACLE_TAU", "INK2_ALLOW_TUNING_OVERRIDE"]
            env_saved = {k: env.get(k) for k in env_keys}
            env_saved = env_saved if args.no_redact_secrets else redact_env(env_saved)
            result_obj = {
                "label": label,
                "run_index": run_index,
                "title": cfg["title"],
                "oracle": cfg["oracle"],
                "cache_ram_mib": cfg["cache_ram_mib"],
                "cache_prompt": True,
                "conversation_cache": int(cfg["cache_ram_mib"]) > 0,
                "preset": str(preset),
                "base_preset": str(args.base_preset),
                "model": args.model,
                "router_mode": True,
                "server_cmd": cmd_saved,
                "env": env_saved,
                "max_tokens": args.max_tokens,
                "ignore_eos": True,
                "temperature": 0,
                "seed": args.seed,
                "top_p": 1,
                "top_k": 0,
                "min_p": 0,
                "presence_penalty": 0,
                "frequency_penalty": 0,
                "repeat_penalty": 1,
                "stream": False,
                "warmup_requests": args.warmup,
                "warmup_records": warmup_records,
                "startup_s_excluded": startup_s,
                "load_elapsed_s": load_elapsed,
                "time_spent_benchmarking_s": session_wall_s,
                "sum_external_wall_s": sum(float(r.get("external_wall_ms", 0) or 0) for r in records) / 1000.0,
                "server_log": str(log_path),
                "requests": records,
                "aggregate": aggregate(records),
                "warnings": [w for r in records for w in r.get("warnings", [])],
            }
            return result_obj
        except Exception as exc:
            last_exc = exc
            tail = tail_text(log_path)
            if attempt < 2 and "Address already in use" in str(exc):
                eprint(f"{label}: port bind race, retrying ({attempt+1}/3)")
                continue
            if tail:
                eprint(f"{label}: server log tail:\n{tail[-2000:]}")
            raise
        finally:
            stop_server(proc)
    assert last_exc is not None
    raise last_exc


def print_config_summary(result: dict[str, Any]) -> None:
    agg = result.get("aggregate", {})
    decode = agg.get("decode_tok_s", {}) if isinstance(agg.get("decode_tok_s"), dict) else {}
    prefill = agg.get("prefill_tok_s", {}) if isinstance(agg.get("prefill_tok_s"), dict) else {}
    print(json_dumps({
        "label": result.get("label"),
        "run_index": result.get("run_index"),
        "time_spent_benchmarking_s": result.get("time_spent_benchmarking_s"),
        "decode_tok_s_mean": decode.get("mean"),
        "prefill_tok_s_mean": prefill.get("mean"),
        "ttft_ms_per_request": agg.get("ttft_ms_per_request"),
        "transition_ms_per_request": agg.get("transition_ms_per_request"),
        "sum_prompt_n": agg.get("sum_prompt_n"),
        "sum_cached_n": agg.get("sum_cached_n"),
        "output_sha256": [r.get("output_sha256") for r in result.get("requests", [])],
        "warnings": result.get("warnings", []),
    }), flush=True)


def build_output(*, args: argparse.Namespace, configs: list[dict[str, Any]], prompts: list[Path], results: list[dict[str, Any]], started_at: str, started_unix_s: float) -> dict[str, Any]:
    base_bytes = args.base_preset.read_bytes()
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": started_at,
        "created_unix_s": started_unix_s,
        "updated_at": utc_now_iso(),
        "host": host_info(),
        "git": git_info(args.repo),
        "binary": {
            "path": str(args.bin),
            "sha256": sha256_file(args.bin) if args.bin.exists() else None,
        },
        "base_preset": str(args.base_preset),
        "base_preset_sha256": sha256_bytes(base_bytes),
        "base_global_section": "[*]",
        "base_inkling_section": f"[{args.model}]",
        "model": args.model,
        "prompt_files": [str(p) for p in prompts],
        "prompt_sha256": {p.name: sha256_file(p) for p in prompts},
        "method": {
            "description": "fresh router process per benchmark run; model preloaded; same conversation; prompts in order; no warmup by default; TTFT/transition_ms reported per request; aggregate stats include mean/sample_stdev/min/max/count/missing; external total wall time measured around request loop",
            "runs_per_config": args.runs,
            "warmup_requests": args.warmup,
            "prompt_count": len(prompts),
            "cache_prompt": True,
            "ignore_eos": True,
            "stream": False,
        },
        "request_defaults": {
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "seed": args.seed,
            "top_p": 1,
            "top_k": 0,
            "min_p": 0,
            "presence_penalty": 0,
            "frequency_penalty": 0,
            "repeat_penalty": 1,
            "cache_prompt": True,
            "ignore_eos": True,
            "stream": False,
        },
        "selected_configs": configs,
        "configs": results,
    }


def main() -> int:
    args = parse_args()
    configs = selected_configs(args)
    prompts = prompt_files(args)
    preflight(args, configs, prompts)

    plan = {
        "schema_version": SCHEMA_VERSION,
        "output": str(args.output),
        "configs": configs,
        "prompts": [str(p) for p in prompts],
        "runs": args.runs,
        "warmup": args.warmup,
        "model": args.model,
        "bin": str(args.bin),
    }
    eprint("PLAN " + json_dumps(plan, indent=None, sort_keys=True))
    if args.dry_run:
        return 0

    started_at = utc_now_iso()
    started_unix_s = time.time()
    results: list[dict[str, Any]] = []
    try:
        for cfg in configs:
            for run_index in range(1, args.runs + 1):
                eprint(f"Running {cfg['label']} run {run_index}/{args.runs}: {cfg['title']}")
                result = run_config_once(args=args, cfg=cfg, prompts=prompts, run_index=run_index)
                results.append(result)
                print_config_summary(result)
                if not args.no_incremental_save:
                    output = build_output(args=args, configs=configs, prompts=prompts, results=results, started_at=started_at, started_unix_s=started_unix_s)
                    atomic_write_json(args.output, output)
    except KeyboardInterrupt:
        eprint("Interrupted; saving partial results if any")
        if results and not args.no_incremental_save:
            output = build_output(args=args, configs=configs, prompts=prompts, results=results, started_at=started_at, started_unix_s=started_unix_s)
            output["interrupted"] = True
            atomic_write_json(args.output, output)
        return 130
    except Exception as exc:
        eprint(f"ERROR: {exc}")
        if results and not args.no_incremental_save:
            output = build_output(args=args, configs=configs, prompts=prompts, results=results, started_at=started_at, started_unix_s=started_unix_s)
            output["error"] = str(exc)
            atomic_write_json(args.output, output)
        return 1

    output = build_output(args=args, configs=configs, prompts=prompts, results=results, started_at=started_at, started_unix_s=started_unix_s)
    atomic_write_json(args.output, output)
    print(f"RAW_JSON={args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
