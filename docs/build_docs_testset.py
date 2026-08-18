"""
Build a fixed 30-question-per-language document comprehension test set:
  - English:  SQuAD (rajpurkar/squad), validation split
  - Russian:  SberQuAD (kuznetsoffandrey/sberquad), validation split
  - Kazakh:   KazQAD (github.com/IS2AI/KazQAD), reading-comprehension test split -
              the HF listing (issai/kazqad) is gated, so pulled directly from the
              CC-BY-SA-licensed GitHub raw file instead.

All three are the same task format (passage + question -> short extracted
answer span), same as each other, no translation performed by us - real
academic-source data in each language's own right. Normalized to a single
schema: {id, passage, question, correct_answer, source}.

Sampling is seeded for reproducibility.
"""
import json
import os
import random
import urllib.request

from datasets import load_dataset

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.join(HERE, "testsets")
N = 30
SEED = 42

KAZQAD_URL = "https://raw.githubusercontent.com/IS2AI/KazQAD/main/data/reading-comprehension/kazqad-reading-comprehension-v1.0-kk-test.jsonl"


def build_english():
    ds = load_dataset("rajpurkar/squad", split="validation")
    items = []
    for i, ex in enumerate(ds):
        if not ex["answers"]["text"]:
            continue
        items.append({
            "id": f"en_{i:04d}",
            "passage": ex["context"],
            "question": ex["question"],
            "correct_answer": ex["answers"]["text"][0],
            "source": "SQuAD",
        })
    random.Random(SEED).shuffle(items)
    return items[:N]


def build_russian():
    ds = load_dataset("kuznetsoffandrey/sberquad", split="validation")
    items = []
    for i, ex in enumerate(ds):
        if not ex["answers"]["text"]:
            continue
        items.append({
            "id": f"ru_{i:04d}",
            "passage": ex["context"],
            "question": ex["question"],
            "correct_answer": ex["answers"]["text"][0],
            "source": "SberQuAD",
        })
    random.Random(SEED).shuffle(items)
    return items[:N]


def build_kazakh():
    with urllib.request.urlopen(KAZQAD_URL, timeout=30) as resp:
        lines = resp.read().decode("utf-8").strip().split("\n")

    items = []
    for i, line in enumerate(lines):
        ex = json.loads(line)
        if not ex["answers"]["text"]:
            continue
        items.append({
            "id": f"kk_{i:04d}",
            "passage": ex["context"],
            "question": ex["question"],
            "correct_answer": ex["answers"]["text"][0],
            "source": "KazQAD",
        })
    random.Random(SEED).shuffle(items)
    return items[:N]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    en = build_english()
    ru = build_russian()
    kk = build_kazakh()

    for lang, items in [("en", en), ("ru", ru), ("kk", kk)]:
        path = os.path.join(OUT_DIR, f"docs_{lang}.json")
        with open(path, "w") as f:
            json.dump(items, f, indent=2, ensure_ascii=False)
        print(f"{lang}: {len(items)} questions -> {path}")


if __name__ == "__main__":
    main()
