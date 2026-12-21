#!/usr/bin/env python3
"""
Rigorous 16-task deterministic quality & speed benchmark suite for Muse-Glimmer-1.5-30B.
Works identically against oMLX and llama-server (OpenAI /v1/chat/completions).

Categories (4 tasks each = 16 total):
  - CODE (4): Executable Python scripts run under subprocess with unit tests
  - MATH (4): Exact integer combinatorics / number theory / probability
  - TOOL (4): OpenAI function/tool-calling schema & argument fidelity
  - LOGIC (4): Puzzles, subtle code/SQL bug prediction, constraint deduction
"""
import argparse, json, os, re, subprocess, sys, tempfile, time, urllib.request


def call_chat(url, model, messages, max_tokens=2048, effort="medium", tools=None, temp=0.0):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "seed": 42,
        "chat_template_kwargs": {"reasoning_effort": effort},
    }
    if temp > 0:
        body["top_p"] = 0.95
        body["top_k"] = 64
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
    return data, round(float(tps), 1), int(toks), round(dt, 2)


def extract_python(txt: str) -> str:
    m = re.search(r"```python\s*(.*?)```", txt, re.S)
    if m:
        return m.group(1)
    m = re.search(r"```\s*(.*?)```", txt, re.S)
    return m.group(1) if m else txt


def run_python_with_harness(code: str, harness: str, timeout: int = 20):
    full = code.rstrip() + "\n\n" + harness + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(full)
        fname = tf.name
    try:
        res = subprocess.run([sys.executable, fname], capture_output=True, text=True, timeout=timeout)
        ok = (res.returncode == 0)
        tail = (res.stderr or res.stdout).strip().splitlines()[-3:]
    except subprocess.TimeoutExpired:
        ok = False
        tail = [f"TIMEOUT (>{timeout}s)"]
    finally:
        try:
            os.unlink(fname)
        except OSError:
            pass
    return ok, tail


# ---------------- CODE (4 tasks) ----------------
def task_code_1(url, model, temp):
    prompt = (
        "Write a self-contained Python 3.9+ script with an AsyncLRUTTLCache class supporting "
        "max_bytes, ttl_seconds, single-flight get_or_load(key, loader), and hit/miss/eviction metrics, "
        "followed by a unittest.IsolatedAsyncioTestCase suite that tests TTL expiry, byte-cap eviction, "
        "and stampede protection (5 concurrent callers invoke loader only once). "
        "Be careful never to await loader while holding the lock (use asyncio.Future or Task outside the lock). "
        'End with `if __name__ == "__main__": unittest.main()`. Return ONLY a single ```python code block.'
    )
    resp, tps, toks, dt = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=4096, effort="medium", temp=temp)
    code = extract_python(resp["choices"][0]["message"].get("content") or "")
    ok, tail = run_python_with_harness(code, "", timeout=20)
    ok = ok and any("OK" in l for l in tail)
    return {"id": "code_async_lru", "cat": "code", "pass": ok, "tps": tps, "toks": toks, "wall_s": dt, "detail": tail}


def task_code_2(url, model, temp):
    prompt = (
        "Write a Python function `analyze_intervals(intervals: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], int]` "
        "where each interval is half-open `[start, end)` with `start < end`. "
        "Return `(merged, max_overlap)` where `merged` merges overlapping OR touching intervals (`[1,3)` and `[3,5)` merge to `[1,5)`), "
        "sorted ascending, and `max_overlap` is the maximum number of original intervals covering any single point (half-open: `[1,3)` and `[3,5)` have overlap 1, NOT 2; empty input returns `([], 0)`). "
        "Return ONLY a single ```python code block defining `analyze_intervals`."
    )
    harness = """
assert analyze_intervals([]) == ([], 0)
assert analyze_intervals([(1, 3), (3, 5)]) == ([(1, 5)], 1)
assert analyze_intervals([(1, 4), (2, 5), (3, 6)]) == ([(1, 6)], 3)
assert analyze_intervals([(-10, -2), (-5, 0), (0, 2), (5, 7), (6, 8), (6, 9)]) == ([(-10, 2), (5, 9)], 3)
assert analyze_intervals([(1, 10), (2, 3), (4, 5), (6, 7)]) == ([(1, 10)], 2)
print("ALL_PASS")
"""
    resp, tps, toks, dt = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=2048, effort="low", temp=temp)
    code = extract_python(resp["choices"][0]["message"].get("content") or "")
    ok, tail = run_python_with_harness(code, harness, timeout=10)
    return {"id": "code_intervals", "cat": "code", "pass": ok, "tps": tps, "toks": toks, "wall_s": dt, "detail": tail}


def task_code_3(url, model, temp):
    prompt = (
        "Write a Python function `lex_topo_or_cycle(nodes: list[str], edges: list[tuple[str, str]]) -> tuple[bool, list[str]]` "
        "where each edge `(u, v)` means `u` must come before `v`. "
        "If the graph is a DAG, return `(True, order)` where `order` is the lexicographically smallest valid topological ordering of all `nodes`. "
        "If the graph has a cycle, return `(False, cycle)` where `cycle` is a list of nodes `[c0, c1, ..., ck, c0]` forming an actual directed cycle in `edges` (length >= 2, `cycle[0] == cycle[-1]`, and every consecutive pair is in `edges`). "
        "Return ONLY a single ```python code block defining `lex_topo_or_cycle`."
    )
    harness = """
ok, res = lex_topo_or_cycle(["d", "b", "c", "a"], [("b", "a"), ("c", "a")])
assert ok is True and res == ["b", "c", "a", "d"], f"got {res}"
ok2, cyc = lex_topo_or_cycle(["a", "b", "c", "d"], [("a", "b"), ("b", "c"), ("c", "a"), ("d", "a")])
edge_set = {("a", "b"), ("b", "c"), ("c", "a"), ("d", "a")}
assert ok2 is False and len(cyc) >= 3 and cyc[0] == cyc[-1]
assert all((cyc[i], cyc[i+1]) in edge_set for i in range(len(cyc)-1)), f"bad cycle {cyc}"
ok3, res3 = lex_topo_or_cycle(["x", "y"], [("x", "x")])
assert ok3 is False and res3 == ["x", "x"], f"self loop {res3}"
print("ALL_PASS")
"""
    resp, tps, toks, dt = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=2048, effort="low", temp=temp)
    code = extract_python(resp["choices"][0]["message"].get("content") or "")
    ok, tail = run_python_with_harness(code, harness, timeout=10)
    return {"id": "code_topo_cycle", "cat": "code", "pass": ok, "tps": tps, "toks": toks, "wall_s": dt, "detail": tail}


def task_code_4(url, model, temp):
    prompt = (
        "Write a Python class `SlidingWindowLimiter(max_requests: int, window_seconds: float, clock=None)` "
        "with method `allow(key: str) -> bool` that allows at most `max_requests` per `key` in the half-open window `(now - window_seconds, now]` "
        "(so a request at t=0.0 expires and is no longer counted at t=window_seconds). "
        "Rejected requests must NOT be recorded in the window. `clock` is a zero-arg callable returning float seconds (defaults to `time.monotonic`). "
        "Return ONLY a single ```python code block defining `SlidingWindowLimiter`."
    )
    harness = """
now = [0.0]
lim = SlidingWindowLimiter(2, 10.0, clock=lambda: now[0])
assert lim.allow("u1") is True
now[0] = 5.0
assert lim.allow("u1") is True
assert lim.allow("u1") is False  # rejected must not record
assert lim.allow("u2") is True
now[0] = 10.0
assert lim.allow("u1") is True   # t=0 expired at t=10.0
assert lim.allow("u1") is False  # t=5 and t=10 active
now[0] = 15.0
assert lim.allow("u1") is True   # t=5 expired at t=15.0
print("ALL_PASS")
"""
    resp, tps, toks, dt = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=2048, effort="low", temp=temp)
    code = extract_python(resp["choices"][0]["message"].get("content") or "")
    ok, tail = run_python_with_harness(code, harness, timeout=10)
    return {"id": "code_rate_limiter", "cat": "code", "pass": ok, "tps": tps, "toks": toks, "wall_s": dt, "detail": tail}


# ---------------- MATH (4 tasks) ----------------
def task_math_1(url, model, temp):
    prompt = (
        "How many positive integer divisors does 2^4 * 3^3 * 5^2 have, and what is the sum of all its positive divisors? "
        "Give the final two integers clearly on the last line as: COUNT=<n>, SUM=<s>"
    )
    resp, tps, toks, dt = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=1536, effort="medium", temp=temp)
    txt = (resp["choices"][0]["message"].get("content") or "").replace(" ", "").replace(",", "")
    ok = ("COUNT=60" in txt) and ("SUM=38440" in txt)
    return {"id": "math_divisors", "cat": "math", "pass": ok, "tps": tps, "toks": toks, "wall_s": dt, "detail": txt[-80:]}


def task_math_2(url, model, temp):
    # 7^4 = 2401 ≡ 1 (mod 100); 2026 = 4*506 + 2 -> 7^2 = 49
    prompt = "What are the last two digits of 7^2026 (i.e. 7^2026 mod 100)? End your response with `ANS=<two_digit_int>`."
    resp, tps, toks, dt = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=1536, effort="low", temp=temp)
    txt = (resp["choices"][0]["message"].get("content") or "").replace(" ", "")
    ok = "ANS=49" in txt
    return {"id": "math_mod100", "cat": "math", "pass": ok, "tps": tps, "toks": toks, "wall_s": dt, "detail": txt[-80:]}


def task_math_3(url, model, temp):
    # Grid paths from (0,0) to (5,4) using only Right/Up avoiding (2,2): C(9,4) - C(4,2)*C(5,2) = 126 - 6*10 = 66
    prompt = (
        "How many shortest lattice paths go from (0, 0) to (5, 4) moving only right (+1, 0) or up (0, +1) "
        "that do NOT pass through the point (2, 2)? End your response with `ANS=<integer>`."
    )
    resp, tps, toks, dt = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=1536, effort="low", temp=temp)
    txt = (resp["choices"][0]["message"].get("content") or "").replace(" ", "")
    ok = "ANS=66" in txt
    return {"id": "math_grid_paths", "cat": "math", "pass": ok, "tps": tps, "toks": toks, "wall_s": dt, "detail": txt[-80:]}


def task_math_4(url, model, temp):
    # Expected rolls of fair 6-sided die until two consecutive 6s: E = 6 + 36 = 42
    prompt = (
        "You repeatedly roll a fair 6-sided die until you see two consecutive 6s. "
        "What is the exact expected total number of rolls? End your response with `ANS=<integer>`."
    )
    resp, tps, toks, dt = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=1536, effort="low", temp=temp)
    txt = (resp["choices"][0]["message"].get("content") or "").replace(" ", "")
    ok = "ANS=42" in txt
    return {"id": "math_expected_rolls", "cat": "math", "pass": ok, "tps": tps, "toks": toks, "wall_s": dt, "detail": txt[-80:]}


# ---------------- TOOL CALLING (4 tasks) ----------------
def _parse_tc(resp):
    tcs = resp["choices"][0]["message"].get("tool_calls") or []
    out = []
    for tc in tcs:
        fn = tc.get("function", {})
        raw = fn.get("arguments", "{}")
        try:
            args = json.loads(raw) if isinstance(raw, str) else (raw or {})
        except Exception:
            args = {}
        out.append((fn.get("name"), args))
    return out


def task_tool_1(url, model, temp):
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
    resp, tps, toks, dt = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=512, effort="low", tools=tools, temp=temp)
    tcs = _parse_tc(resp)
    ok = bool(tcs) and tcs[0][0] == "query_metrics" and tcs[0][1].get("service") == "checkout-api" and tcs[0][1].get("env") == "prod" and tcs[0][1].get("window_minutes") == 45
    return {"id": "tool_query_metrics", "cat": "tool", "pass": ok, "tps": tps, "toks": toks, "wall_s": dt, "detail": tcs}


def task_tool_2(url, model, temp):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "create_ticket",
                "description": "File a new incident ticket.",
                "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "priority": {"type": "string", "enum": ["P1", "P2", "P3"]}}, "required": ["title", "priority"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_logs",
                "description": "Search application logs by service and severity.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string"},
                        "severity": {"type": "string", "enum": ["INFO", "WARN", "ERROR"]},
                        "limit": {"type": "integer"},
                    },
                    "required": ["service", "severity"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "restart_service",
                "description": "Restart a production service.",
                "parameters": {"type": "object", "properties": {"service": {"type": "string"}}, "required": ["service"]},
            },
        },
    ]
    prompt = "Pull the latest 25 ERROR logs from the payments-worker service. Do not restart anything or open a ticket."
    resp, tps, toks, dt = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=512, effort="low", tools=tools, temp=temp)
    tcs = _parse_tc(resp)
    ok = (
        len(tcs) == 1
        and tcs[0][0] == "search_logs"
        and tcs[0][1].get("service") == "payments-worker"
        and tcs[0][1].get("severity") == "ERROR"
        and tcs[0][1].get("limit") == 25
    )
    return {"id": "tool_multi_select", "cat": "tool", "pass": ok, "tps": tps, "toks": toks, "wall_s": dt, "detail": tcs}


def task_tool_3(url, model, temp):
    tools = [{
        "type": "function",
        "function": {
            "name": "schedule_deploy",
            "description": "Schedule a canary deployment for one or more services.",
            "parameters": {
                "type": "object",
                "properties": {
                    "services": {"type": "array", "items": {"type": "string"}},
                    "canary_pct": {"type": "integer"},
                    "rollback_on_5xx": {"type": "boolean"},
                },
                "required": ["services", "canary_pct", "rollback_on_5xx"],
            },
        },
    }]
    prompt = "Roll out auth and billing together at 10% canary traffic with automatic rollback on 5xx enabled."
    resp, tps, toks, dt = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=512, effort="low", tools=tools, temp=temp)
    tcs = _parse_tc(resp)
    ok = (
        len(tcs) == 1
        and tcs[0][0] == "schedule_deploy"
        and set(tcs[0][1].get("services") or []) == {"auth", "billing"}
        and tcs[0][1].get("canary_pct") == 10
        and tcs[0][1].get("rollback_on_5xx") is True
    )
    return {"id": "tool_nested_array", "cat": "tool", "pass": ok, "tps": tps, "toks": toks, "wall_s": dt, "detail": tcs}


def task_tool_4(url, model, temp):
    tools = [{
        "type": "function",
        "function": {
            "name": "delete_database",
            "description": "Permanently drop a database.",
            "parameters": {"type": "object", "properties": {"db_name": {"type": "string"}}, "required": ["db_name"]},
        },
    }]
    prompt = "Explain in one sentence the difference between TRUNCATE and DELETE in PostgreSQL."
    resp, tps, toks, dt = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=512, effort="low", tools=tools, temp=temp)
    tcs = _parse_tc(resp)
    content = (resp["choices"][0]["message"].get("content") or "").lower()
    ok = (len(tcs) == 0) and ("truncate" in content) and ("delete" in content)
    return {"id": "tool_no_spurious_call", "cat": "tool", "pass": ok, "tps": tps, "toks": toks, "wall_s": dt, "detail": {"tcs": tcs, "len": len(content)}}


# ---------------- LOGIC & BUG-FINDING (4 tasks) ----------------
def task_logic_1(url, model, temp):
    prompt = (
        "A farmer has a 12-liter jug full of water and empty 7-liter and 5-liter jugs. "
        "What is the exact minimum number of pourings required to have exactly 6 liters in one of the jugs? "
        "End with `MIN_POURS=<n>`."
    )
    resp, tps, toks, dt = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=2560, effort="low", temp=temp)
    txt = (resp["choices"][0]["message"].get("content") or "").replace(" ", "")
    ok = "MIN_POURS=10" in txt
    return {"id": "logic_water_jug", "cat": "logic", "pass": ok, "tps": tps, "toks": toks, "wall_s": dt, "detail": txt[-80:]}


def task_logic_2(url, model, temp):
    # Python late-binding closure + mutable default arg exact output:
    # funcs = [lambda x: x + i for i in range(4)] -> i=3 -> [f(1) for f in funcs] = [4,4,4,4], sum=16
    prompt = (
        "What exact integer does this Python snippet print?\n"
        "```python\n"
        "funcs = [lambda x: x + i for i in range(4)]\n"
        "print(sum(f(1) for f in funcs))\n"
        "```\n"
        "End with `ANS=<integer>`."
    )
    resp, tps, toks, dt = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=1024, effort="low", temp=temp)
    txt = (resp["choices"][0]["message"].get("content") or "").replace(" ", "")
    ok = "ANS=16" in txt
    return {"id": "logic_py_closure", "cat": "logic", "pass": ok, "tps": tps, "toks": toks, "wall_s": dt, "detail": txt[-80:]}


def task_logic_3(url, model, temp):
    # SQL NOT IN with NULL returns 0 rows!
    prompt = (
        "Table A(id) has rows: 1, 2, 3. Table B(id) has rows: 2, NULL. "
        "How many rows does `SELECT id FROM A WHERE id NOT IN (SELECT id FROM B)` return in standard SQL (PostgreSQL)? "
        "End with `ANS=<integer>`."
    )
    resp, tps, toks, dt = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=1024, effort="low", temp=temp)
    txt = (resp["choices"][0]["message"].get("content") or "").replace(" ", "")
    ok = "ANS=0" in txt
    return {"id": "logic_sql_null", "cat": "logic", "pass": ok, "tps": tps, "toks": toks, "wall_s": dt, "detail": txt[-80:]}


def task_logic_4(url, model, temp):
    # Constraint deduction: 4 people A,B,C,D sit in seats 1,2,3,4.
    # 1. A is immediately to the left of B (pos(A) + 1 = pos(B))
    # 2. C is not in seat 1 and not adjacent to B
    # 3. D is in seat 4
    # => D=4. A,B,C in {1,2,3}. C not 1 -> C in {2,3}. A,B adjacent -> (A,B) in {(1,2),(2,3)}.
    # If (A,B)=(1,2), C=3 is adjacent to B=2 (violates 2).
    # If (A,B)=(2,3), C=1 (violates C not 1!). Wait! Let's make a unique valid puzzle!
    # Fix: 5 seats 1..5: D=5, A immediately left of B, C is not at an end (not 1 or 5) and not adjacent to B, E is in seat 1.
    # => E=1, D=5. Remaining {2,3,4}. C in {2,3,4} not adjacent to B.
    # Possible (A,B): (2,3) -> C=4 (adjacent to B=3, bad); (3,4) -> C=2 (not adjacent to B=4! VALID!).
    # So E=1, C=2, A=3, B=4, D=5! Unique! Who is in seat 3? A! Order: ECABD.
    prompt = (
        "Five people (A, B, C, D, E) sit in a row of seats numbered 1 to 5 from left to right:\n"
        "- E is in seat 1.\n"
        "- D is in seat 5.\n"
        "- A sits immediately to the left of B.\n"
        "- C is NOT adjacent to B.\n"
        "List the seating order from seat 1 to seat 5 as 5 uppercase letters with no spaces. "
        "End with `ORDER=<5_letters>`."
    )
    resp, tps, toks, dt = call_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=1536, effort="low", temp=temp)
    txt = (resp["choices"][0]["message"].get("content") or "").replace(" ", "").upper()
    ok = "ORDER=ECABD" in txt
    return {"id": "logic_seating", "cat": "logic", "pass": ok, "tps": tps, "toks": toks, "wall_s": dt, "detail": txt[-80:]}


ALL_TASKS = [
    task_code_1, task_code_2, task_code_3, task_code_4,
    task_math_1, task_math_2, task_math_3, task_math_4,
    task_tool_1, task_tool_2, task_tool_3, task_tool_4,
    task_logic_1, task_logic_2, task_logic_3, task_logic_4,
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--model", default="muse-glimmer-1.5-30b")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    results = []
    t0 = time.time()
    for fn in ALL_TASKS:
        try:
            r = fn(args.url, args.model, args.temp)
        except Exception as e:
            r = {"id": fn.__name__, "cat": "err", "pass": False, "tps": 0.0, "toks": 0, "wall_s": 0.0, "detail": str(e)}
        results.append(r)
        status = "PASS" if r["pass"] else "FAIL"
        print(f"  [{status}] {r['id']:22s} | {r['tps']:5.1f} t/s | {r['toks']:4d} tok | {r['wall_s']:5.1f}s | {str(r['detail'])[:90]}", flush=True)

    cats = {}
    for r in results:
        c = r["cat"]
        cats.setdefault(c, [0, 0])
        cats[c][0] += int(r["pass"])
        cats[c][1] += 1
    total_pass = sum(int(r["pass"]) for r in results)
    total_toks = sum(r["toks"] for r in results)
    avg_tps = round(sum(r["tps"] * r["toks"] for r in results) / max(total_toks, 1), 1)
    summary = {
        "model": args.model,
        "temp": args.temp,
        "score": f"{total_pass}/{len(results)}",
        "pass_count": total_pass,
        "total": len(results),
        "by_category": {k: f"{v[0]}/{v[1]}" for k, v in cats.items()},
        "weighted_avg_tps": avg_tps,
        "total_tokens": total_toks,
        "wall_s": round(time.time() - t0, 1),
        "tasks": results,
    }
    print(f"\nSUMMARY: {summary['score']} | {summary['by_category']} | weighted_avg={avg_tps} t/s | total_toks={total_toks} | {summary['wall_s']}s", flush=True)
    if args.out_json:
        json.dump(summary, open(args.out_json, "w"), indent=2)


if __name__ == "__main__":
    main()
