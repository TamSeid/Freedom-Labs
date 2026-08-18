"""
Run a 200-question multilingual math test set (testsets/math_{lang}.json)
through a Qwen text model via maas.cloud-native.kz's OpenAI-compatible
/chat/completions endpoint (confirmed working, unlike the audio endpoints
which needed the DashScope-style surface instead).

Some Qwen models return chain-of-thought in a separate `reasoning_content`
field alongside the final `content` - we score only `content`, and log
reasoning_tokens separately since they're billed but not the answer itself.
"""
import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

HERE = os.path.dirname(os.path.dirname(__file__))  # QWEN PROJECT/
MATH_DIR = os.path.dirname(__file__)
URL_SUFFIX = "/chat/completions"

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
    # fallback: a lone letter on its own line, or at the very end
    m = re.search(r"\b([A-E])\b\s*$", content.strip(), re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return None


def ask(api_key, base_url, model, question, timeout=100, max_retries=3):
    prompt = PROMPT_TEMPLATE.format(question=question["question"], options_block=format_options(question["options"]))
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 4096,
    }
    t0 = time.monotonic()
    backoff = 3
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                base_url + URL_SUFFIX,
                json=payload,
                headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
                timeout=timeout,
            )
        except requests.exceptions.RequestException as e:
            if attempt == max_retries - 1:
                return {"error": f"network error: {e}", "latency_sec": time.monotonic() - t0}
            time.sleep(backoff)
            backoff *= 2
            continue
        if resp.status_code == 429:
            time.sleep(backoff)
            backoff *= 2
            continue
        break
    elapsed = time.monotonic() - t0

    if resp.status_code != 200:
        return {"error": f"HTTP {resp.status_code}: {resp.text[:300]}", "latency_sec": elapsed}

    body = resp.json()
    try:
        message = body["choices"][0]["message"]
        content = message.get("content", "")
        reasoning = message.get("reasoning_content")
    except (KeyError, IndexError) as e:
        return {"error": f"unexpected response shape: {e}: {json.dumps(body)[:300]}", "latency_sec": elapsed}

    usage = body.get("usage", {})
    predicted = extract_answer(content)

    return {
        "predicted_letter": predicted,
        "raw_content": content,
        "has_reasoning": reasoning is not None,
        "latency_sec": elapsed,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": usage.get("completion_tokens_details", {}).get("reasoning_tokens"),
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
    api_key = env["MAAS_API_KEY"]
    base_url = env["MAAS_BASE_URL"]

    with open(os.path.join(MATH_DIR, "testsets", f"math_{args.lang}.json")) as f:
        questions = json.load(f)
    if args.limit:
        questions = questions[: args.limit]

    safe_model = args.model.replace("/", "_")
    out_name = args.out or f"results_{safe_model}_{args.lang}.json"
    out_path = os.path.join(MATH_DIR, "qwen", out_name)

    results_by_id = {}
    lock = threading.Lock()
    done_count = [0]

    def worker(q):
        r = ask(api_key, base_url, args.model, q)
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
    else:
        print("No successful results.")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
