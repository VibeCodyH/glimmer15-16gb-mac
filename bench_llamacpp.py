#!/usr/bin/env python3
import argparse, json, os, re, subprocess, sys, time, urllib.request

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
    parts = ["Review the following service modules and summarize the 5 highest-severity concurrency and memory bugs with exact function names and fixes.\n"]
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

def stop_ollama_models():
    try:
        out = subprocess.check_output(["/opt/homebrew/bin/ollama", "ps"], text=True)
        for line in out.splitlines()[1:]:
            name = line.split()[0]
            subprocess.run(["/opt/homebrew/bin/ollama", "stop", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass

def wait_ready(proc, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False, f"exited with code {proc.returncode}"
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=2) as r:
                if r.status == 200:
                    return True, "ok"
        except Exception:
            pass
        time.sleep(0.4)
    return False, "timeout"

def chat(prompt, max_tokens=384, effort="low", temp=None):
    body = {
        "model": "muse-glimmer-1.5-30b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "seed": 42,
        "cache_prompt": False,
        "chat_template_kwargs": {"reasoning_effort": effort},
    }
    if temp is not None:
        body["temperature"] = temp
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read().decode())
    dt = time.time() - t0
    timings = data.get("timings", {})
    msg = data["choices"][0]["message"]
    draft_n = timings.get("draft_n", 0) or 0
    draft_acc = timings.get("draft_n_accepted", 0) or 0
    return {
        "wall_s": round(dt, 2),
        "pp_n": timings.get("prompt_n"),
        "pp_tps": round(timings.get("prompt_per_second", 0.0), 1),
        "tg_n": timings.get("predicted_n"),
        "tg_tps": round(timings.get("predicted_per_second", 0.0), 1),
        "draft_n": draft_n,
        "draft_acc": draft_acc,
        "acc_pct": round(100.0 * draft_acc / draft_n, 1) if draft_n else None,
        "preview": (msg.get("content") or msg.get("reasoning_content") or "")[:120].replace("\n", " "),
    }

def run_case(label, model_path, extra_args, bin_path="~/llm/llama.cpp/master-glimmer15/llama-server", skip_5k=False, temp=None, max_tok=256):
    stop_ollama_models()
    time.sleep(0.8)
    swap0 = get_swap_mb()
    cmd = [
        os.path.expanduser(bin_path),
        "-m", os.path.expanduser(model_path),
        "--alias", "muse-glimmer-1.5-30b",
        "--load-mode", "mmap",
        "--cache-ram", "0",
        "-fa", "on", "--fit", "off",
        "-np", "1", "--jinja",
        "--log-verbosity", "4",
        "--temp", "1.0" if temp is None else str(temp),
        "--top-p", "0.95", "--top-k", "64",
        "--host", "127.0.0.1", "--port", str(PORT),
    ] + extra_args
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", label)
    log_path = f"/tmp/bench_g15_{safe}.log"
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        try:
            ok, reason = wait_ready(proc, timeout=180)
            if not ok:
                txt = open(log_path).read()
                print(f"\n=== {label}: FAILED ({reason}) ===", flush=True)
                for l in txt.splitlines()[-20:]:
                    print(" ", l, flush=True)
                return None
            _ = chat("Say OK.", max_tokens=8, effort="low", temp=temp)
            rss0 = get_rss_gib(proc.pid)
            res_code = chat(CODE_PROMPT, max_tokens=max_tok, effort="low", temp=temp)
            res_think = chat(THINK_PROMPT, max_tokens=max_tok, effort="high", temp=temp)
            res_5k = None if skip_5k else chat(PROMPT_5K, max_tokens=192, effort="low", temp=temp)
            rss1 = get_rss_gib(proc.pid)
            swap1 = get_swap_mb()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    txt = open(log_path).read()
    oom = ("Insufficient Memory" in txt) or ("OutOfMemory" in txt) or ("failed to allocate" in txt)
    mtl_lines = [l.strip() for l in txt.splitlines() if "MTL0" in l and ("free" in l or "MiB" in l) or "sched_new:" in l or "offloaded" in l]
    print(f"\n=== {label} (OOM={oom}) ===", flush=True)
    print(f"  RSS: {rss0:.2f} -> {rss1:.2f} GiB | Swap: {swap0:.1f} -> {swap1:.1f} MiB (delta {swap1-swap0:+.1f} MiB)", flush=True)
    for ml in mtl_lines[:6]:
        print("  LOG:", ml, flush=True)
    print(f"  CODE : pp={res_code['pp_tps']} t/s ({res_code['pp_n']}t) | tg={res_code['tg_tps']} t/s ({res_code['tg_n']}t) | acc={res_code['acc_pct']}% ({res_code['draft_acc']}/{res_code['draft_n']})", flush=True)
    print(f"  THINK: pp={res_think['pp_tps']} t/s ({res_think['pp_n']}t) | tg={res_think['tg_tps']} t/s ({res_think['tg_n']}t) | acc={res_think['acc_pct']}% ({res_think['draft_acc']}/{res_think['draft_n']})", flush=True)
    if res_5k:
        print(f"  5K   : pp={res_5k['pp_tps']} t/s ({res_5k['pp_n']}t) | tg={res_5k['tg_tps']} t/s ({res_5k['tg_n']}t) | acc={res_5k['acc_pct']}% ({res_5k['draft_acc']}/{res_5k['draft_n']})", flush=True)
    print(f"  PREV_CODE : {res_code['preview']}", flush=True)
    print(f"  PREV_THINK: {res_think['preview']}", flush=True)
    return {"label": label, "oom": oom, "rss": round(rss1, 2), "swap_delta": round(swap1-swap0, 1), "code": res_code, "think": res_think, "p5k": res_5k}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--temp", type=float, default=None)
    p.add_argument("--max-tok", type=int, default=256)
    p.add_argument("--skip-5k", action="store_true")
    p.add_argument("extra", nargs=argparse.REMAINDER)
    args = p.parse_args()
    extra = [x for x in args.extra if x != "--"]
    run_case(args.label, args.model, extra, skip_5k=args.skip_5k, temp=args.temp, max_tok=args.max_tok)
