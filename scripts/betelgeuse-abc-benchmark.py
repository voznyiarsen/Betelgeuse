#!/usr/bin/env python3
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get('BETELGEUSE_BENCH_WORK', str(REPO.parent)))
BASE_PRESET = Path(os.environ.get('BETELGEUSE_BENCH_PRESET', str(WORK / 'models.ini')))
BIN = Path(os.environ.get('BETELGEUSE_BENCH_BIN', str(REPO / 'build/bin/bel-server')))
LIB = Path(os.environ.get('BETELGEUSE_BENCH_LIB', str(REPO / 'build/bin')))
PROMPTS = Path(os.environ.get('BETELGEUSE_BENCH_PROMPTS', str(REPO / 'benchmark-prompts')))
SCRATCH = Path(os.environ.get('BETELGEUSE_BENCH_SCRATCH', '/tmp'))
MODEL = os.environ.get('BETELGEUSE_BENCH_MODEL', 'Inkling-2-Mini-Uncensored-131k')
SECTION = f'[{MODEL}]'
ORACLE_CODA = Path(os.environ.get('INK2_ORACLE_CODA', str(WORK / 'best_coda_tap01_i8.bin')))
ORACLE_PRE = Path(os.environ.get('INK2_ORACLE_PRE', str(WORK / 'best_pre_tap6_i8.bin')))
MAX_TOKENS = int(os.environ.get('BETELGEUSE_BENCH_MAX_TOKENS', '128'))
SEED = int(os.environ.get('BETELGEUSE_BENCH_SEED', '12345'))
CACHE_RAM_MIB = int(os.environ.get('BETELGEUSE_BENCH_CACHE_RAM_MIB', '4096'))
API_KEY = os.environ.get('BETELGEUSE_BENCH_API_KEY', 'keylogthekeytolog')
OUTPUT_JSON = Path(os.environ.get('BETELGEUSE_BENCH_OUTPUT', str(WORK / 'betelgeuse-abc-benchmark.json')))

CONFIGS = [
    ('A', 'Oracle enabled + conversation cache', True, CACHE_RAM_MIB),
    ('B', 'Oracle disabled + conversation cache', False, CACHE_RAM_MIB),
    ('C', 'Oracle enabled + no conversation cache', True, 0),
]


def request(url, payload=None, method=None, timeout=1200):
    data = None if payload is None else json.dumps(payload, separators=(',', ':')).encode()
    req = urllib.request.Request(url, data=data, method=method or ('POST' if data is not None else 'GET'))
    req.add_header('Authorization', f'Bearer {API_KEY}')
    if data is not None:
        req.add_header('Content-Type', 'application/json')
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read()
        raise RuntimeError(f'HTTP {exc.code} {url}: {body.decode(errors="replace")}') from exc
    elapsed = time.perf_counter() - started
    return json.loads(body) if body else None, elapsed


def wait_ready(base, proc, timeout=180):
    deadline = time.perf_counter() + timeout
    last = None
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'server exited early rc={proc.returncode}')
        try:
            request(base + '/health', timeout=3)
            return
        except Exception as exc:
            last = exc
            time.sleep(0.25)
    raise RuntimeError(f'server not ready: {last}')


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def make_preset(label, cache_ram):
    src = BASE_PRESET.read_text()
    out = []
    in_target = False
    inserted = False
    for line in src.splitlines(True):
        stripped = line.strip()
        if stripped.startswith('[') and stripped.endswith(']'):
            if in_target and not inserted:
                out.append(f'cache-ram = {cache_ram}\n')
                inserted = True
            in_target = stripped == SECTION
        if in_target and stripped.lower().startswith('cache-ram'):
            out.append(f'cache-ram = {cache_ram}\n')
            inserted = True
            continue
        out.append(line)
    if in_target and not inserted:
        out.append(f'cache-ram = {cache_ram}\n')
    if not any(x.strip() == SECTION for x in out):
        raise RuntimeError(f'missing {SECTION} in {BASE_PRESET}')
    path = SCRATCH / f'betelgeuse-bench-{label}.ini'
    path.write_text(''.join(out))
    return path


def numeric_mean(values):
    vals = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(float(v))]
    return statistics.fmean(vals) if vals else None


def aggregate(records):
    keys = ['decode_tok_s', 'prefill_tok_s', 'prompt_ms', 'prompt_n', 'cached_n', 'predicted_ms', 'predicted_n', 'transition_ms', 'external_wall_ms']
    result = {'n': len(records)}
    result['ttft_ms_per_request'] = [r.get('ttft_ms') for r in records]
    result['transition_ms_per_request'] = [r.get('transition_ms') for r in records]
    for key in keys:
        vals = [r[key] for r in records if isinstance(r.get(key), (int, float)) and math.isfinite(float(r[key]))]
        result[key] = {
            'mean': statistics.fmean(vals) if vals else None,
            'sample_stdev': statistics.stdev(vals) if len(vals) > 1 else 0.0 if vals else None,
            'min': min(vals) if vals else None,
            'max': max(vals) if vals else None,
        }
    prompt_ms = sum(r.get('prompt_ms', 0) or 0 for r in records)
    predicted_ms = sum(r.get('predicted_ms', 0) or 0 for r in records)
    prompt_n = sum(r.get('prompt_n', 0) or 0 for r in records)
    predicted_n = sum(r.get('predicted_n', 0) or 0 for r in records)
    result['sum_prompt_n'] = prompt_n
    result['sum_cached_n'] = sum(r.get('cached_n', 0) or 0 for r in records)
    result['sum_predicted_n'] = predicted_n
    result['effective_prefill_tok_s_total'] = prompt_n / (prompt_ms / 1000.0) if prompt_ms > 0 else None
    result['effective_decode_tok_s_total'] = predicted_n / (predicted_ms / 1000.0) if predicted_ms > 0 else None
    result['sum_server_prompt_ms'] = prompt_ms
    result['sum_server_predicted_ms'] = predicted_ms
    result['sum_server_transition_ms'] = sum(r.get('transition_ms', 0) or 0 for r in records)
    return result


def run_config(label, title, oracle, cache_ram):
    preset = make_preset(label, cache_ram)
    port = free_port()
    base = f'http://127.0.0.1:{port}'
    log_path = SCRATCH / f'betelgeuse-bench-{label}-server.log'
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = str(LIB) + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    env['INK2_ORACLE'] = '1' if oracle else '0'
    env['INK2_ORACLE_CODA'] = str(ORACLE_CODA)
    env['INK2_ORACLE_PRE'] = str(ORACLE_PRE)
    env['INK2_ORACLE_TAU'] = '0.22'
    env.pop('INK2_ALLOW_TUNING_OVERRIDE', None)
    env.pop('INK2_SPEC_DRAFT_N_MAX', None)
    env.pop('INK2_SPEC_FORCE', None)
    env.pop('INK2_SPEC_DIAG', None)
    env.pop('INK2_ROUTE_PROFILE', None)
    env.pop('INK2_SPLIT_FETCH', None)
    cmd = [
        str(BIN), '--host', '127.0.0.1', '--port', str(port),
        '--models-preset', str(preset), '--models-max', '1', '--models-autoload',
        '--api-key', API_KEY, '--cors-origins', 'localhost',
        '--reasoning-preserve', '--kv-unified',
    ]
    proc = None
    with log_path.open('wb') as log:
        proc = subprocess.Popen(cmd, cwd=WORK, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            startup_started = time.perf_counter()
            wait_ready(base, proc)
            _, load_elapsed = request(base + '/models/load', {'model': MODEL}, timeout=1200)
            try:
                telemetry_after_load, _ = request(base + f'/betelgeuse/telemetry?model={MODEL}', timeout=10)
            except Exception:
                telemetry_after_load = None
            startup_s = time.perf_counter() - startup_started + 0.0
            # `load_elapsed` is included in startup_s by construction; no need to add it again.
            session_started = time.perf_counter()
            messages = []
            records = []
            prompt_texts = [(PROMPTS / f'{i}.md').read_text() for i in (1, 2, 3)]
            for index, prompt in enumerate(prompt_texts, 1):
                messages.append({'role': 'user', 'content': prompt})
                payload = {
                    'model': MODEL,
                    'messages': copy.deepcopy(messages),
                    'max_tokens': MAX_TOKENS,
                    'temperature': 0,
                    'seed': SEED,
                    'top_p': 1,
                    'top_k': 0,
                    'min_p': 0,
                    'presence_penalty': 0,
                    'frequency_penalty': 0,
                    'repeat_penalty': 1,
                    'ignore_eos': True,
                    'cache_prompt': True,
                    'stream': False,
                }
                req_started = time.perf_counter()
                response, external_http_s = request(base + '/v1/chat/completions', payload)
                external_wall_s = time.perf_counter() - req_started
                try:
                    telemetry, _ = request(base + f'/betelgeuse/telemetry?model={MODEL}', timeout=10)
                except Exception:
                    telemetry = None
                choice = response['choices'][0]
                message = choice.get('message') or {}
                timings = response.get('timings') or {}
                usage = response.get('usage') or {}
                content = message.get('content') or ''
                reasoning = message.get('reasoning_content') or ''
                canonical = json.dumps({'content': content, 'reasoning_content': reasoning, 'finish_reason': choice.get('finish_reason')}, sort_keys=True, separators=(',', ':'))
                rec = {
                    'request_index': index,
                    'prompt_file': f'{index}.md',
                    'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                    'ttft_ms': timings.get('ttft_ms'),
                    'decode_tok_s': timings.get('predicted_per_second'),
                    'prefill_tok_s': timings.get('prompt_per_second'),
                    'prompt_ms': timings.get('prompt_ms'),
                    'prompt_n': timings.get('prompt_n'),
                    'cached_n': timings.get('cache_n'),
                    'predicted_ms': timings.get('predicted_ms'),
                    'predicted_n': timings.get('predicted_n'),
                    'transition_ms': timings.get('transition_ms'),
                    'external_wall_ms': external_wall_s * 1000.0,
                    'external_http_ms': external_http_s * 1000.0,
                    'finish_reason': choice.get('finish_reason'),
                    'prompt_tokens_reported': usage.get('prompt_tokens'),
                    'completion_tokens_reported': usage.get('completion_tokens'),
                    'output_sha256': hashlib.sha256(canonical.encode()).hexdigest(),
                    'content_sha256': hashlib.sha256(content.encode()).hexdigest(),
                    'reasoning_sha256': hashlib.sha256(reasoning.encode()).hexdigest(),
                    'memory': (((telemetry or {}).get('memory')) if isinstance(telemetry, dict) else None),
                    'telemetry': telemetry,
                    'content': content,
                    'reasoning_content': reasoning,
                    'raw_timings': timings,
                }
                records.append(rec)
                assistant = {'role': 'assistant', 'content': content}
                if reasoning:
                    assistant['reasoning_content'] = reasoning
                messages.append(assistant)
            session_wall_s = time.perf_counter() - session_started
            return {
                'label': label,
                'title': title,
                'oracle': oracle,
                'cache_ram_mib': cache_ram,
                'cache_prompt': True,
                'conversation_cache': cache_ram > 0,
                'preset': str(preset),
                'base_preset': str(BASE_PRESET),
                'model': MODEL,
                'router_mode': True,
                'server_cmd': cmd,
                'env': {k: env.get(k) for k in ['INK2_ORACLE','INK2_ORACLE_CODA','INK2_ORACLE_PRE','INK2_ORACLE_TAU','INK2_ALLOW_TUNING_OVERRIDE']},
                'max_tokens': MAX_TOKENS,
                'ignore_eos': True,
                'temperature': 0,
                'seed': SEED,
                'top_p': 1,
                'top_k': 0,
                'min_p': 0,
                'presence_penalty': 0,
                'frequency_penalty': 0,
                'repeat_penalty': 1,
                'stream': False,
                'startup_s_excluded': startup_s,
                'time_spent_benchmarking_s': session_wall_s,
                'sum_external_wall_s': sum(r['external_wall_ms'] for r in records) / 1000.0,
                'memory_after_load': (((telemetry_after_load or {}).get('memory')) if isinstance(telemetry_after_load, dict) else None),
                'telemetry_after_load': telemetry_after_load,
                'requests': records,
                'aggregate': aggregate(records),
            }
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=10)
                except ProcessLookupError:
                    pass


def main():
    base_bytes = BASE_PRESET.read_bytes()
    base_sha = hashlib.sha256(base_bytes).hexdigest()
    results = []
    for label, title, oracle, cache_ram in CONFIGS:
        print(f'Running {label}: {title}', flush=True)
        result = run_config(label, title, oracle, cache_ram)
        results.append(result)
        mem = result.get('memory_after_load') or {}
        print(json.dumps({
            'label': label,
            'time_spent_benchmarking_s': result['time_spent_benchmarking_s'],
            'aggregate': {k: result['aggregate'].get(k, {}).get('mean') if isinstance(result['aggregate'].get(k), dict) else result['aggregate'].get(k) for k in ['decode_tok_s', 'prefill_tok_s', 'transition_ms']},
            'ttft_ms_per_request': result['aggregate']['ttft_ms_per_request'],
            'transition_ms_per_request': result['aggregate']['transition_ms_per_request'],
            'memory_after_load': {
                'vram': (mem.get('vram') or {}),
                'system_ram': (mem.get('system_ram') or {}),
            },
            'sum_prompt_n': result['aggregate']['sum_prompt_n'],
            'sum_cached_n': result['aggregate']['sum_cached_n'],
            'output_sha256': [r['output_sha256'] for r in result['requests']],
        }, indent=2), flush=True)
    output = {
        'created_unix_s': time.time(),
        'base_preset_sha256': base_sha,
        'base_preset': str(BASE_PRESET),
        'base_global_section': '[*]',
        'base_inkling_section': SECTION,
        'prompt_files': [str(PROMPTS / f'{i}.md') for i in (1,2,3)],
        'prompt_sha256': {str(i): hashlib.sha256((PROMPTS / f'{i}.md').read_bytes()).hexdigest() for i in (1,2,3)},
        'method': 'fresh router process per benchmark; model preloaded; same conversation; prompts 1,2,3; no warmup; TTFT and transition_ms separate per request; arithmetic mean for Decode/Prefill/transition_ms; external total wall time',
        'configs': results,
    }
    OUTPUT_JSON.write_text(json.dumps(output, indent=2, sort_keys=True) + '\n')
    print(f'RAW_JSON={OUTPUT_JSON}', flush=True)

if __name__ == '__main__':
    main()
