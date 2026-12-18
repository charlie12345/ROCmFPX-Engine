#!/usr/bin/env python3
"""
Official HumanEval + HumanEval+ (EvalPlus) benchmark runner against rocmfpx-engine --server.
Uses EvalPlus's exact OpenAIChatDecoder prompt format, tree-sitter evalplus.sanitize,
and official evalplus.evaluate (base HumanEval + 80x expanded HumanEval+ tests).
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from evalplus.data import get_human_eval_plus, write_jsonl
from evalplus.sanitize import sanitize


INSTRUCTION_PREFIX = (
    "Please provide a self-contained Python script that solves the following problem "
    "in a markdown code block:"
)


def call_chat_completion(base_url: str, model: str, user_msg: str,
                         max_tokens: int, temperature: float,
                         enable_thinking: bool,
                         top_p: float = 0.95,
                         top_k: int = 0,
                         reasoning_effort: str = "",
                         think_loop_guard: bool = False,
                         think_budget: int = 0,
                         answer_tail: int = 0) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": user_msg}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "enable_thinking": enable_thinking,
        "cache_prompt": False,
    }
    if temperature > 0.0:
        payload["top_p"] = top_p
        if top_k > 0:
            payload["top_k"] = top_k
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if think_loop_guard:
        payload["think_loop_guard"] = True
        if think_budget > 0:
            payload["think_budget"] = think_budget
        if answer_tail > 0:
            payload["answer_tail_tokens"] = answer_tail
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_for_server(base_url: str, timeout_s: float = 60.0) -> None:
    health_url = base_url.rstrip("/")
    if health_url.endswith("/v1"):
        health_url = health_url[:-3]
    health_url += "/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Server at {health_url} did not become healthy within {timeout_s}s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8095/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b-rocmfpx")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", default="./evalplus-runs")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20, help="GPU top-k when temperature > 0 (0 disables)")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--reasoning-effort", default="")
    ap.add_argument("--think-loop-guard", action="store_true")
    ap.add_argument("--think-budget", type=int, default=0)
    ap.add_argument("--answer-tail", type=int, default=512)
    ap.add_argument("--task-ids", default="", help="Optional comma-separated HumanEval task IDs")
    ap.add_argument("--resume", action="store_true", help="Resume from existing raw/sanitized JSONL files")
    ap.add_argument("--limit", type=int, default=0, help="0 = all 164 problems")
    ap.add_argument("--parallel", type=int, default=8)
    args = ap.parse_args()

    wait_for_server(args.base_url)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"{args.label}.raw.jsonl"
    san_path = out_dir / f"{args.label}.sanitized.jsonl"
    sum_path = out_dir / f"{args.label}.summary.json"

    problems = get_human_eval_plus()
    if args.task_ids.strip():
        task_ids = [t.strip() for t in args.task_ids.split(",") if t.strip() in problems]
    else:
        task_ids = list(problems.keys())
        if args.limit > 0:
            task_ids = task_ids[: args.limit]

    raw_samples = []
    san_samples = []
    done_ids = set()
    if args.resume and raw_path.exists() and san_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                raw_samples.append(obj)
                done_ids.add(obj["task_id"])
        for line in san_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                san_samples.append(json.loads(line))
        print(f"[{args.label}] Resuming with {len(done_ids)}/{len(task_ids)} tasks already completed.", flush=True)
    else:
        raw_path.write_text("", encoding="utf-8")
        san_path.write_text("", encoding="utf-8")

    print(f"[{args.label}] Loaded {len(task_ids)} HumanEval+ tasks. Starting generation...", flush=True)

    decode_speeds = []
    prefill_speeds = []
    total_prompt_tok = 0
    total_gen_tok = 0
    total_decode_ms = 0.0
    total_prefill_ms = 0.0
    empty_content_cnt = 0
    length_finish_cnt = 0
    t_start = time.perf_counter()

    for idx, tid in enumerate(task_ids, 1):
        if tid in done_ids:
            continue
        prob = problems[tid]
        user_msg = f"{INSTRUCTION_PREFIX}\n```python\n{prob['prompt'].strip()}\n```"
        resp = call_chat_completion(
            args.base_url,
            args.model,
            user_msg,
            args.max_tokens,
            args.temperature,
            args.enable_thinking,
            top_p=args.top_p,
            top_k=args.top_k,
            reasoning_effort=args.reasoning_effort,
            think_loop_guard=args.think_loop_guard,
            think_budget=args.think_budget,
            answer_tail=args.answer_tail,
        )
        choice = resp["choices"][0]
        content = choice["message"].get("content") or ""
        finish_reason = choice.get("finish_reason") or ""
        usage = resp.get("usage") or {}
        timings = resp.get("timings") or {}

        ptok = int(usage.get("prompt_tokens", 0))
        gtok = int(usage.get("completion_tokens", 0))
        pms = float(timings.get("prefill_ms", 0.0))
        dms = float(timings.get("decode_ms", 0.0))
        dtps = float(timings.get("decode_tok_s", 0.0))
        ptps = float(timings.get("prefill_tok_s", 0.0))

        total_prompt_tok += ptok
        total_gen_tok += gtok
        total_prefill_ms += pms
        total_decode_ms += dms
        if not content.strip():
            empty_content_cnt += 1
        if finish_reason == "length":
            length_finish_cnt += 1
        if dtps > 0:
            decode_speeds.append(dtps)
        if ptps > 0:
            prefill_speeds.append(ptps)

        san = sanitize(content, entrypoint=prob["entry_point"])
        if not san.strip():
            # Fallback if model emitted a bare indented body without def header
            san = sanitize(prob["prompt"] + content, entrypoint=prob["entry_point"])

        raw_item = {"task_id": tid, "solution": content}
        san_item = {"task_id": tid, "solution": san}
        raw_samples.append(raw_item)
        san_samples.append(san_item)
        with raw_path.open("a", encoding="utf-8") as rf:
            rf.write(json.dumps(raw_item) + "\n")
        with san_path.open("a", encoding="utf-8") as sf:
            sf.write(json.dumps(san_item) + "\n")

        if idx % 10 == 0 or idx == len(task_ids):
            elapsed = time.perf_counter() - t_start
            agg_dec = (1000.0 * total_gen_tok / total_decode_ms) if total_decode_ms > 0 else 0.0
            med_dec = statistics.median(decode_speeds) if decode_speeds else 0.0
            print(
                f"[{args.label}] {idx:3d}/{len(task_ids)} | elapsed={elapsed:5.1f}s | "
                f"gen_tok={total_gen_tok:6d} | agg_decode={agg_dec:5.1f} tok/s | "
                f"med_decode={med_dec:5.1f} tok/s | empty={empty_content_cnt} len_cut={length_finish_cnt}",
                flush=True,
            )

    wall_s = time.perf_counter() - t_start
    write_jsonl(str(raw_path), raw_samples)
    write_jsonl(str(san_path), san_samples)

    print(f"[{args.label}] Running official evalplus.evaluate on {san_path}...", flush=True)
    eval_cmd = [
        sys.executable,
        "-m",
        "evalplus.evaluate",
        "--dataset",
        "humaneval",
        "--samples",
        str(san_path),
        "--parallel",
        str(args.parallel),
    ]
    eval_proc = subprocess.run(eval_cmd, capture_output=True, text=True, check=False)
    print(eval_proc.stdout, flush=True)
    if eval_proc.stderr:
        print(eval_proc.stderr, file=sys.stderr, flush=True)

    # Parse eval_results.json written alongside sanitized.jsonl by evalplus
    res_json_path = out_dir / f"{args.label}.sanitized_eval_results.json"
    base_pass = 0
    plus_pass = 0
    n_eval = 0
    if res_json_path.exists():
        res_data = json.loads(res_json_path.read_text(encoding="utf-8"))
        eval_map = res_data.get("eval", {})
        n_eval = len(eval_map)
        for tid, items in eval_map.items():
            if not items:
                continue
            item = items[0]
            b_ok = (item.get("base_status") == "pass")
            p_ok = b_ok and (item.get("plus_status") == "pass")
            if b_ok:
                base_pass += 1
            if p_ok:
                plus_pass += 1

    summary = {
        "label": args.label,
        "tasks": len(task_ids),
        "evaluated": n_eval,
        "humaneval_base_pass": base_pass,
        "humaneval_base_pass1": (base_pass / n_eval) if n_eval else 0.0,
        "humaneval_plus_pass": plus_pass,
        "humaneval_plus_pass1": (plus_pass / n_eval) if n_eval else 0.0,
        "wall_s": round(wall_s, 2),
        "total_prompt_tokens": total_prompt_tok,
        "total_gen_tokens": total_gen_tok,
        "agg_decode_tok_s": round((1000.0 * total_gen_tok / total_decode_ms), 2) if total_decode_ms > 0 else 0.0,
        "median_decode_tok_s": round(statistics.median(decode_speeds), 2) if decode_speeds else 0.0,
        "agg_prefill_tok_s": round((1000.0 * total_prompt_tok / total_prefill_ms), 2) if total_prefill_ms > 0 else 0.0,
        "empty_content_count": empty_content_cnt,
        "length_finish_count": length_finish_cnt,
        "raw_path": str(raw_path),
        "sanitized_path": str(san_path),
        "eval_results_path": str(res_json_path),
        "eval_returncode": eval_proc.returncode,
    }
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.label}] SUMMARY: {json.dumps(summary, indent=2)}", flush=True)
    return eval_proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
