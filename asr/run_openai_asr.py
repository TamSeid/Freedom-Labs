"""
Run the local LibriSpeech test-clean baseline (asr_testset/) through an
OpenAI transcription model, computing per-clip WER, latency, and RTF —
mirrors run_qwen_asr.py so results are directly comparable.
"""
import argparse
import json
import os
import time

import jiwer
import pandas as pd
import requests

HERE = os.path.dirname(os.path.dirname(__file__))  # student_lab/ root, for .env
ASR_DIR = os.path.dirname(__file__)
URL = "https://api.openai.com/v1/audio/transcriptions"

NORMALIZE = jiwer.Compose(
    [
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.ReduceToListOfListOfWords(),
    ]
)


def load_env():
    env = {}
    with open(os.path.join(HERE, ".env")) as f:
        for line in f:
            line = line.strip()
            if line and "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k] = v
    return env


def transcribe(api_key, model, wav_path, timeout=60, language=None):
    t0 = time.monotonic()
    data = {"model": model}
    if language:
        data["language"] = language
    with open(wav_path, "rb") as f:
        resp = requests.post(
            URL,
            headers={"Authorization": "Bearer " + api_key},
            files={"file": (os.path.basename(wav_path), f, "audio/wav")},
            data=data,
            timeout=timeout,
        )
    elapsed = time.monotonic() - t0

    if resp.status_code != 200:
        return {"error": f"HTTP {resp.status_code}: {resp.text[:300]}", "latency_sec": elapsed}

    body = resp.json()
    return {
        "text": body.get("text", ""),
        "latency_sec": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="whisper-1")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--testset", default="asr_testset", help="asr_testset (clean) or asr_testset_other (noisy)")
    parser.add_argument("--language", default=None, help="ISO-639-1 language hint, e.g. kk")
    args = parser.parse_args()

    testset_dir = os.path.join(ASR_DIR, args.testset)
    manifest_path = os.path.join(testset_dir, "manifest.json")
    suffix = "" if args.testset == "asr_testset" else "_" + args.testset.replace("asr_testset_", "")
    if args.language:
        suffix += f"_lang-{args.language}"

    env = load_env()
    api_key = env["OPENAI_API_KEY"]

    with open(manifest_path) as f:
        manifest = json.load(f)
    if args.limit:
        manifest = manifest[: args.limit]

    out_name = args.out or f"results_openai_{args.model}{suffix}.json"
    out_path = os.path.join(ASR_DIR, out_name)

    results = []
    for i, clip in enumerate(manifest):
        wav_path = os.path.join(testset_dir, clip["wav_path"])
        r = transcribe(api_key, args.model, wav_path, language=args.language)
        r["id"] = clip["id"]
        r["reference_text"] = clip["reference_text"]
        r["duration_sec"] = clip["duration_sec"]
        if "error" not in r:
            r["rtf"] = round(r["latency_sec"] / clip["duration_sec"], 4)
        results.append(r)

        status = "ERR" if "error" in r else "ok"
        print(f"[{i + 1}/{len(manifest)}] {clip['id']} {status} ({r['latency_sec']:.2f}s)")

        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    df = pd.DataFrame(results)
    ok = df[~df["error"].notna()] if "error" in df.columns else df
    n_err = len(df) - len(ok)

    if len(ok) > 0:
        wer = jiwer.wer(
            ok["reference_text"].tolist(),
            ok["text"].tolist(),
            reference_transform=NORMALIZE,
            hypothesis_transform=NORMALIZE,
        )
        print(f"\n=== openai/{args.model} ===")
        print(f"Clips: {len(ok)} ok, {n_err} errored")
        print(f"WER: {wer * 100:.2f}%")
        print(f"Mean latency: {ok['latency_sec'].mean():.2f}s")
        print(f"Mean RTF: {ok['rtf'].mean():.4f}")
        print(f"Total audio duration: {ok['duration_sec'].sum() / 60:.1f} min")
    else:
        print("No successful results.")

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
