"""
Run a multilingual math test set (testsets/math_{lang}.json) through a
Google Gemini text model via generateContent. Mirrors run_qwen_math.py's
prompt/parsing/scoring so results are directly comparable. Gemini doesn't
expose its chain-of-thought text (only a thoughtsTokenCount + an opaque
thoughtSignature blob), unlike Qwen's visible reasoning_content.
"""
import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

HERE = os.path.dirname(os.path.dirname(__file__))
MATH_DIR = os.path.dirname(__file__)

PROMPT_TEMPLATE = """Solve this multiple-choice math problem. Think if you need to, but end your response with a new line in exactly this format:
Answer: <letter>

Question: {question}

Options:
{options_block}"""


def load_env():
    env = {}
    with open(os.path.join(HERE, ".env")) as f:
        for line in f:
            line = line.strip()
            if line and "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k] = v
    return env


def format_options(options):
    return "\n".join(f"{letter}) {text}" for letter, text in options.items())


def extract_answer(content):
    if not content:
        return None
    m = re.search(r"Answer:\s*([A-E])\b", content, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([A-E])\b\s*$", content.strip(), re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return None


def ask(api_key, model, question, timeout=100, max_retries=3):
    prompt = PROMPT_TEMPLATE.format(question=question["question"], options_block=format_options(question["options"]))
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {"contents": [{"parts": [{"text": prompt}]}]}

    t0 = time.monotonic()
    backoff = 3
    for attempt in range(max_retries):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
        except requests.exceptions.RequestException as e:
            if attempt == max_retries - 1:
                return {"error": f"network error: {e}", "latency_sec": time.monotonic() - t0}
            time.sleep(backoff)
            backoff *= 2
            continue
        if resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After")
            time.sleep(float(retry_after) if retry_after else backoff)
            backoff *= 2
            continue
        break
    elapsed = time.monotonic() - t0

    if resp.status_code != 200:
        return {"error": f"HTTP {resp.status_code}: {resp.text[:300]}", "latency_sec": elapsed}

    body = resp.json()
    try:
        candidate = body["candidates"][0]
        content = "".join(p.get("text", "") for p in candidate["content"]["parts"])
    except (KeyError, IndexError) as e:
        return {"error": f"unexpected response shape: {e}: {json.dumps(body)[:300]}", "latency_sec": elapsed}

    usage = body.get("usageMetadata", {})
    predicted = extract_answer(content)

    return {
        "predicted_letter": predicted,
        "raw_content": content,
        "latency_sec": elapsed,
        "prompt_tokens": usage.get("promptTokenCount"),
        "completion_tokens": usage.get("candidatesTokenCount"),
        "reasoning_tokens": usage.get("thoughtsTokenCount"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--lang", required=True, choices=["en", "ru", "kk"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--concurrency", type=int, default=12)
    args = parser.parse_args()

    env = load_env()
    api_key = env["GOOGLE_API_KEY"]

    with open(os.path.join(MATH_DIR, "testsets", f"math_{args.lang}.json")) as f:
        questions = json.load(f)
    if args.limit:
        questions = questions[: args.limit]

    out_name = args.out or f"results_{args.model}_{args.lang}.json"
    out_path = os.path.join(MATH_DIR, "google", out_name)

    results_by_id = {}
    lock = threading.Lock()
    done_count = [0]

    def worker(q):
        r = ask(api_key, args.model, q)
        r["id"] = q["id"]
        r["correct_letter"] = q["correct_letter"]
        if "error" not in r:
            r["is_correct"] = r["predicted_letter"] == q["correct_letter"]
        with lock:
            results_by_id[q["id"]] = r
            done_count[0] += 1
            status = "ERR" if "error" in r else ("OK " if r.get("is_correct") else "X  ")
            print(f"[{done_count[0]}/{len(questions)}] {q['id']} {status} ({r['latency_sec']:.2f}s)")
            ordered = [results_by_id[qq["id"]] for qq in questions if qq["id"] in results_by_id]
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "w") as f:
                json.dump(ordered, f, indent=2, ensure_ascii=False)

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(worker, questions))

    results = [results_by_id[q["id"]] for q in questions]
    ok = [r for r in results if "error" not in r]
    n_err = len(results) - len(ok)
    if ok:
        acc = sum(r["is_correct"] for r in ok) / len(ok)
        mean_lat = sum(r["latency_sec"] for r in ok) / len(ok)
        print(f"\n=== {args.model} ({args.lang}) ===")
        print(f"Answered: {len(ok)}, errored: {n_err}")
        print(f"Accuracy: {acc * 100:.2f}%")
        print(f"Mean latency: {mean_lat:.2f}s")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
