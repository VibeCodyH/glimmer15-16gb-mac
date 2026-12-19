#!/usr/bin/env python3
"""Apples-to-apples benchmark harness for oMLX v0.8.7 (solo & DFlash-2) on M2 Pro 16 GB."""
import argparse, json, os, re, shutil, subprocess, sys, time, urllib.request

PORT = 8099
URL = f"http://127.0.0.1:{PORT}"

CODE_PROMPT = (
    "Write a complete, production-ready Python asyncio LRU+TTL cache class with "
    "stampede protection (single-flight per key), max memory byte cap, hit/miss/eviction "
    "metrics, and unit tests using unittest. Return only clean, well-typed code."
)

THINK_PROMPT = (
    "A farmer has a 12-liter jug full of water and empty 7-liter and 5-liter jugs. "
    "Find the minimum number of pourings required to measure out exactly 6 liters, "
    "prove no shorter sequence exists, and show every intermediate state."
)


def make_5k_prompt():
    parts = [
        "Review the following service modules and summarize the 5 highest-severity "
        "concurrency and memory bugs with exact function names and fixes.\n"
    ]
    for i in range(23):
        parts.append(f"""
--- Module service_{i:02d}.py ---
class WorkerPool_{i:02d}:
    def __init__(self, max_workers={4 + (i % 8)}, timeout_ms={150 + i * 17}):
        self.queue = []
        self.inflight = {{}}
        self.cache_epoch = {i * 13 + 7}
        self.limit = {1024 * (1 + (i % 5))}

    async def dispatch_{i:02d}(self, req_id: str, payload: bytes, retry: int = {i % 3}):
        if req_id in self.inflight:
            return self.inflight[req_id]
        if len(self.queue) > self.limit:
            self.queue.pop(0)
        token = f"tok-{{req_id}}-{{self.cache_epoch}}-{{len(payload)}}"
        self.inflight[req_id] = token
        self.queue.append((req_id, payload[:256], retry))
        if retry > 0 and (len(payload) % {3 + (i % 7)}) == 0:
            self.cache_epoch += 1
        return token
""")
    parts.append("\nNow list the top 5 architectural/concurrency bugs across these modules concisely.")
    return "".join(parts)


PROMPT_5K = make_5k_prompt()


def get_swap_mb():
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9.]+)M", out)
    return float(m.group(1)) if m else -1.0


def get_rss_gib(pid):
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(out) / (1024 * 1024)
    except Exception:
        return -1.0


def wait_ready(proc, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False, f"exited with code {proc.returncode}"
        try:
            with urllib.request.urlopen(f"{URL}/v1/models", timeout=2) as r:
                if r.status == 200:
                    return True, "ok"
        except Exception:
            pass
        time.sleep(0.5)
    return False, "timeout"


def chat_stream(model_id, prompt, max_tokens=256, effort="low", temp=0.0):
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"reasoning_effort": effort},
    }
    if temp > 0:
        body["top_p"] = 0.95
        body["top_k"] = 64
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    t_first = None
    chunks = []
    usage = {}
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw_line in r:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.time()
                    chunks.append(txt)
    t_end = time.time()
    pp_n = usage.get("prompt_tokens", 0)
    tg_n = usage.get("completion_tokens", len(chunks))
    ttft = (t_first - t0) if t_first else (t_end - t0)
    gen_s = max(t_end - (t_first or t0), 1e-6)
    pp_tps = round(pp_n / max(ttft, 1e-6), 1)
    tg_tps = round(max(tg_n - 1, 1) / gen_s, 1)
    if "generation_tps" in usage:
        tg_tps = round(float(usage["generation_tps"]), 1)
    if "prompt_tps" in usage:
        pp_tps = round(float(usage["prompt_tps"]), 1)
    return {
        "wall_s": round(t_end - t0, 2),
        "ttft_s": round(ttft, 2),
        "pp_n": pp_n,
        "pp_tps": pp_tps,
        "tg_n": tg_n,
        "tg_tps": tg_tps,
        "preview": "".join(chunks)[:120].replace("\n", " "),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--draft-model", default=None)
    ap.add_argument("--block-size", type=int, default=8)
    ap.add_argument("--verify-mode", default="adaptive")
    ap.add_argument("--draft-window", type=int, default=512)
    ap.add_argument("--kv-scheme", default="affine4")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-tok", type=int, default=256)
    ap.add_argument("--skip-5k", action="store_true")
    args = ap.parse_args()

    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", args.label)
    base_path = f"/tmp/omlx_base_{safe}"
    shutil.rmtree(base_path, ignore_errors=True)
    os.makedirs(base_path, exist_ok=True)

    # Global oMLX settings: enable chunked prefill + prefill_memory_guard (prevents 16 GB Metal prefill OOM!)
    gcfg = {
        "scheduler": {
            "max_concurrent_requests": 1,
            "chunked_prefill": True,
        },
        "memory": {
            "prefill_memory_guard": True,
            "memory_guard_tier": "custom",
            "memory_guard_custom_ceiling_gb": 13.5,
            "prefill_safe_zone_ratio": 0.75,
            "prefill_min_chunk_tokens": 32,
        },
        "cache": {
            "enabled": False,
        },
    }
    json.dump(gcfg, open(os.path.join(base_path, "settings.json"), "w"), indent=2)

    mcfg = {}
    if args.kv_scheme == "affine4":
        mcfg.update({"turboquant_kv_enabled": True, "turboquant_kv_scheme": "affine4", "turboquant_kv_bits": 4})
    elif args.kv_scheme == "none":
        mcfg.update({"turboquant_kv_enabled": False})
    if args.draft_model:
        mcfg.update({
            "dflash_enabled": True,
            "dflash_draft_model": os.path.expanduser(args.draft_model),
            "dflash_draft_quant_enabled": False,
            "dflash_block_size": args.block_size,
            "dflash_verify_mode": args.verify_mode,
            "dflash_draft_window_size": args.draft_window,
        })
    json.dump({"version": 4, "models": {args.model_id: mcfg}}, open(os.path.join(base_path, "model_settings.json"), "w"), indent=2)

    swap0 = get_swap_mb()
    omlx_py = os.path.expanduser("~/llm/omlx-venv/bin/python")
    serve_script = os.environ.get("OMLX_SERVE_SCRIPT")
    cmd = ([omlx_py, serve_script, "serve"] if serve_script else [os.path.expanduser("~/llm/omlx-venv/bin/omlx"), "serve"]) + [
        "--model-dir", os.path.expanduser(args.model_dir),
        "--base-path", base_path,
        "--host", "127.0.0.1", "--port", str(PORT),
        "--headless", "--no-hf-cache", "--no-cache",
        "--max-concurrent-requests", "1",
        "--log-level", "info",
    ]
    log_path = f"/tmp/bench_omlx_{safe}.log"
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        try:
            ok, reason = wait_ready(proc, timeout=180)
            if not ok:
                print(f"\n=== {args.label}: FAILED ({reason}) ===", flush=True)
                for l in open(log_path).read().splitlines()[-25:]:
                    print(" ", l, flush=True)
                return
            _ = chat_stream(args.model_id, "Say OK.", max_tokens=8, effort="low", temp=args.temp)
            rss0 = get_rss_gib(proc.pid)
            res_code = chat_stream(args.model_id, CODE_PROMPT, max_tokens=args.max_tok, effort="low", temp=args.temp)
            res_think = chat_stream(args.model_id, THINK_PROMPT, max_tokens=args.max_tok, effort="high", temp=args.temp)
            res_5k = None if args.skip_5k else chat_stream(args.model_id, PROMPT_5K, max_tokens=192, effort="low", temp=args.temp)
            rss1 = get_rss_gib(proc.pid)
            swap1 = get_swap_mb()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    txt = open(log_path).read()
    oom = ("Insufficient Memory" in txt) or ("OutOfMemory" in txt) or ("kIOGPU" in txt) or ("METAL_ERROR" in txt)
    print(f"\n=== {args.label} (OOM={oom}) ===", flush=True)
    print(f"  RSS: {rss0:.2f} -> {rss1:.2f} GiB | Swap: {swap0:.1f} -> {swap1:.1f} MiB (delta {swap1-swap0:+.1f} MiB)", flush=True)
    print(f"  CODE : pp={res_code['pp_tps']} t/s ({res_code['pp_n']}t, ttft={res_code['ttft_s']}s) | tg={res_code['tg_tps']} t/s ({res_code['tg_n']}t)", flush=True)
    print(f"  THINK: pp={res_think['pp_tps']} t/s ({res_think['pp_n']}t, ttft={res_think['ttft_s']}s) | tg={res_think['tg_tps']} t/s ({res_think['tg_n']}t)", flush=True)
    if res_5k:
        print(f"  5K   : pp={res_5k['pp_tps']} t/s ({res_5k['pp_n']}t, ttft={res_5k['ttft_s']}s) | tg={res_5k['tg_tps']} t/s ({res_5k['tg_n']}t)", flush=True)
    print(f"  PREV_CODE : {res_code['preview']}", flush=True)
    print(f"  PREV_THINK: {res_think['preview']}", flush=True)
    for l in txt.splitlines():
        if any(k in l for k in ["Loaded model:", "MTP[", "Chat completion:", "DFlash drafter loaded", "ERROR", "Prefill failed", "chunk"]):
            print("  LOG:", l.strip()[:180], flush=True)


if __name__ == "__main__":
    main()
