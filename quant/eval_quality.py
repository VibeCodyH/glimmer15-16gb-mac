#!/usr/bin/env python3
"""End-to-end 4-task quality verification suite for Muse-Glimmer-1.5-30B (llama-server & oMLX):
1. Executable Python asyncio LRU+TTL cache + unittest execution
2. Exact math / combinatorics verification
3. OpenAI function/tool calling schema fidelity
4. Exact BFS-verified water-jug logic puzzle
"""
import argparse, json, re, subprocess, sys, tempfile, time, urllib.request


def call_chat(url, model, messages, max_tokens=1024, effort="medium", tools=None, temp=0.0):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "seed": 42,
        "chat_template_kwargs": {"reasoning_effort": effort},
    }
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read().decode())
    dt = time.time() - t0
    timings = data.get("timings", {})
    usage = data.get("usage", {})
    toks = timings.get("predicted_n") or usage.get("completion_tokens", 0)
    tps = timings.get("predicted_per_second") or usage.get("generation_tps") or (toks / max(dt, 1e-6))
    return data, round(float(tps), 1), int(toks)


def test_code_exec(url, model):
    prompt = (
        "Write a self-contained Python 3.9+ script with an AsyncLRUTTLCache class supporting "
        "max_bytes, ttl_seconds, single-flight get_or_load(key, loader), and hit/miss/eviction metrics, "
        "followed by a unittest.IsolatedAsyncioTestCase suite that tests TTL expiry, byte-cap eviction, "
        "and stampede protection (5 concurrent callers invoke loader only once). "
        "Be careful never to await loader while holding the lock (use asyncio.Future or Task outside the lock). "
        'End with `if __name__ == "__main__": unittest.main()`. Return ONLY a single ```python code block.'
    )
    resp, tps, toks = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=4096, effort="medium", temp=0.0)
    txt = resp["choices"][0]["message"].get("content") or ""
    m = re.search(r"```python\s*(.*?)```", txt, re.S)
    code = m.group(1) if m else txt
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        fname = tf.name
    try:
        res = subprocess.run([sys.executable, fname], capture_output=True, text=True, timeout=20)
        passed = (res.returncode == 0) and ("OK" in res.stderr or "OK" in res.stdout)
        tail = (res.stderr or res.stdout).strip().splitlines()[-3:]
    except subprocess.TimeoutExpired:
        passed = False
        tail = ["TIMEOUT (>20s, likely lock deadlock)"]
    return {"pass": passed, "tg_tps": tps, "tokens": toks, "stderr_tail": tail}


def test_math(url, model):
    prompt = (
        "How many positive integer divisors does 2^4 * 3^3 * 5^2 have, and what is the sum of all its positive divisors? "
        "Give the final two integers clearly on the last line as: COUNT=<n>, SUM=<s>"
    )
    resp, tps, toks = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=1024, effort="medium", temp=0.0)
    txt = resp["choices"][0]["message"].get("content") or ""
    ok_cnt = "COUNT=60" in txt.replace(" ", "")
    ok_sum = "SUM=38440" in txt.replace(" ", "").replace(",", "")
    return {
        "pass": ok_cnt and ok_sum,
        "count_ok": ok_cnt,
        "sum_ok": ok_sum,
        "tg_tps": tps,
        "tail": txt.strip().splitlines()[-2:] if txt.strip() else [],
    }


def test_tool_call(url, model):
    tools = [{
        "type": "function",
        "function": {
            "name": "query_metrics",
            "description": "Query service latency metrics for a given environment and window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "env": {"type": "string", "enum": ["dev", "staging", "prod"]},
                    "window_minutes": {"type": "integer"},
                    "percentile": {"type": "number"},
                },
                "required": ["service", "env", "window_minutes"],
            },
        },
    }]
    prompt = "Check p99 latency for the checkout-api service in prod over the last 45 minutes."
    resp, tps, toks = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=512, effort="low", tools=tools, temp=0.0)
    msg = resp["choices"][0]["message"]
    tcs = msg.get("tool_calls") or []
    ok = False
    parsed = None
    if tcs:
        fn = tcs[0].get("function", {})
        try:
            args = json.loads(fn.get("arguments", "{}")) if isinstance(fn.get("arguments"), str) else (fn.get("arguments") or {})
            parsed = {"name": fn.get("name"), "args": args}
            ok = (
                fn.get("name") == "query_metrics"
                and args.get("service") == "checkout-api"
                and args.get("env") == "prod"
                and args.get("window_minutes") == 45
            )
        except Exception:
            pass
    return {"pass": ok, "parsed": parsed, "tg_tps": tps}


def test_logic(url, model):
    prompt = (
        "A farmer has a 12-liter jug full of water and empty 7-liter and 5-liter jugs. "
        "What is the exact minimum number of pourings required to have exactly 6 liters in one of the jugs? "
        "End with `MIN_POURS=<n>`."
    )
    resp, tps, toks = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=2048, effort="low", temp=0.0)
    txt = resp["choices"][0]["message"].get("content") or ""
    ok = "MIN_POURS=10" in txt.replace(" ", "")
    return {"pass": ok, "tg_tps": tps, "tail": txt.strip().splitlines()[-2:] if txt.strip() else []}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--model", default="muse-glimmer-1.5-30b")
    args = ap.parse_args()
    r1 = test_code_exec(args.url, args.model)
    print("CODE_EXEC:", json.dumps(r1), flush=True)
    r2 = test_math(args.url, args.model)
    print("MATH     :", json.dumps(r2), flush=True)
    r3 = test_tool_call(args.url, args.model)
    print("TOOL_CALL:", json.dumps(r3), flush=True)
    r4 = test_logic(args.url, args.model)
    print("LOGIC    :", json.dumps(r4), flush=True)
    score = sum(int(r["pass"]) for r in (r1, r2, r3, r4))
    print(f"QUALITY_SCORE: {score}/4", flush=True)
