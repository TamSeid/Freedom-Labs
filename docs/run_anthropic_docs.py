"""
Run a 30-question-per-language document comprehension test set through an
Anthropic Claude model via /v1/messages. Mirrors run_qwen_docs.py.
"""
import argparse
import json
import os
import re
import string
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

HERE = os.path.dirname(os.path.dirname(__file__))
DOCS_DIR = os.path.dirname(__file__)
URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"

PROMPT_TEMPLATE = """Answer the question using only the passage below. Give the shortest possible exact answer (a word or short phrase, not a full sentence). Think if you need to, but end your response with a new line in exactly this format:
Answer: <short answer>

Passage: {passage}

Question: {question}"""


def load_env():
    env = {}
    with open(os.path.join(HERE, ".env")) as f:
        for line in f:
            line = line.strip()
            if line and "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k] = v
    return env


def normalize(text):
    text = text.lower().strip()
    text = "".join(c for c in text if c not in string.punctuation)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_correct(predicted, correct):
    if not predicted:
        return False
    p, c = normalize(predicted), normalize(correct)
    if not c:
        return False
    return c in p or p in c


def extract_answer(content):
    if not content:
        return None
    m = re.search(r"Answer:\s*(.+)", content, re.IGNORECASE)
    if m:
        return m.group(1).strip().strip(".")
    return content.strip().split("\n")[-1].strip()


def ask(api_key, model, question, timeout=100, max_retries=3):
    prompt = PROMPT_TEMPLATE.format(passage=question["passage"], question=question["question"])
    payload = {
        "model": model,
        "max_tokens": 2000,
        "messages": [{"role": "user", "content": prompt}],
    }
    t0 = time.monotonic()
    backoff = 3
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                URL, json=payload,
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": ANTHROPIC_VERSION,
                    "content-type": "application/json",
                },
                timeout=timeout,
            )
        except requests.exceptions.RequestException as e:
            if attempt == max_retries - 1:
                return {"error": f"network error: {e}", "latency_sec": time.monotonic() - t0}
            time.sleep(backoff)
            backoff *= 2
            continue
        if resp.status_code == 429 or resp.status_code == 529:
            time.sleep(backoff)
            backoff *= 2
            continue
        break
    elapsed = time.monotonic() - t0

    if resp.status_code != 200:
        return {"error": f"HTTP {resp.status_code}: {resp.text[:300]}", "latency_sec": elapsed}

    body = resp.json()
    try:
        blocks = body["content"]
        content = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    except (KeyError, IndexError) as e:
        return {"error": f"unexpected response shape: {e}: {json.dumps(body)[:300]}", "latency_sec": elapsed}

    usage = body.get("usage", {})
    predicted = extract_answer(content)

    return {
        "predicted_answer": predicted,
        "raw_content": content,
        "latency_sec": elapsed,
        "prompt_tokens": usage.get("input_tokens"),
        "completion_tokens": usage.get("output_tokens"),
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
    api_key = env["ANTHROPIC_API_KEY"]

    with open(os.path.join(DOCS_DIR, "testsets", f"docs_{args.lang}.json")) as f:
        questions = json.load(f)
    if args.limit:
        questions = questions[: args.limit]

    out_name = args.out or f"results_{args.model}_{args.lang}.json"
    out_path = os.path.join(DOCS_DIR, "anthropic", out_name)

    results_by_id = {}
    lock = threading.Lock()
    done_count = [0]

    def worker(q):
        r = ask(api_key, args.model, q)
        r["id"] = q["id"]
        r["correct_answer"] = q["correct_answer"]
        if "error" not in r:
            r["is_correct"] = is_correct(r["predicted_answer"], q["correct_answer"])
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
