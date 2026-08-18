"""
Run the local LibriSpeech test-clean baseline (asr_testset/) through a Qwen
ASR model on the maas.cloud-native.kz platform, computing per-clip WER,
latency, and RTF, and saving a results table for cross-provider comparison.

Endpoint/payload format confirmed empirically (docs page is JS-rendered and
not fetchable): DashScope-style multimodal-generation API, not the
OpenAI-compatible /v1/chat/completions surface. Audio can be sent as either
a public URL or an inline base64 data URI - we use base64 since our clips
are local files.
"""
import argparse
import base64
import json
import os
import time
import urllib.request

import jiwer
import pandas as pd

HERE = os.path.dirname(os.path.dirname(__file__))  # student_lab/ root, for .env
ASR_DIR = os.path.dirname(__file__)
GEN_URL = "https://maas.cloud-native.kz/api/v1/services/aigc/multimodal-generation/generation"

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


def transcribe(api_key, model, wav_path, enable_itn=False, timeout=60, language=None):
    with open(wav_path, "rb") as f:
        audio_bytes = f.read()
    data_uri = "data:audio/wav;base64," + base64.b64encode(audio_bytes).decode()

    # fun-asr-flash-2026-06-15 shares this endpoint with qwen3-asr-flash but
    # needs an explicit format field, unlike qwen3-asr-flash which auto-detects.
    parameters = {"asr_options": {"enable_itn": enable_itn}}
    if language:
        parameters["asr_options"]["language"] = language
    if "fun-asr-flash" in model:
        parameters["format"] = "wav"

    payload = {
        "model": model,
        "input": {
            "messages": [
                {"role": "user", "content": [{"audio": data_uri}]}
            ]
        },
        "parameters": parameters,
    }

    req = urllib.request.Request(
        GEN_URL,
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
        },
        method="POST",
    )

    t0 = time.monotonic()
    max_retries = 4
    backoff = 3
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read())
            break
        except urllib.error.HTTPError as e:
            elapsed = time.monotonic() - t0
            err_body = e.read().decode()
            return {"error": f"HTTP {e.code}: {err_body[:300]}", "latency_sec": elapsed}
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if attempt == max_retries - 1:
                return {"error": f"network error: {e}", "latency_sec": time.monotonic() - t0}
            time.sleep(backoff)
            backoff *= 2
    elapsed = time.monotonic() - t0

    try:
        if "fun-asr-flash" in model:
            # different response shape: output.output.text (or .sentence.text)
            out = body["output"]["output"]
            text = out.get("text") or out.get("sentence", {}).get("text", "")
            lang, emotion = None, None
        else:
            choice = body["output"]["choices"][0]
            text = "".join(c.get("text", "") for c in choice["message"]["content"])
            annotations = choice["message"].get("annotations", [])
            lang = next((a.get("language") for a in annotations if a.get("type") == "audio_info"), None)
            emotion = next((a.get("emotion") for a in annotations if a.get("type") == "audio_info"), None)
    except (KeyError, IndexError) as e:
        return {"error": f"unexpected response shape: {e}: {json.dumps(body)[:300]}", "latency_sec": elapsed}

    usage = body.get("usage", {})
    return {
        "text": text,
        "language": lang,
        "emotion": emotion,
        "latency_sec": elapsed,
        "audio_tokens": usage.get("audio_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "usage_seconds": usage.get("seconds"),
        "request_id": body.get("request_id"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen/qwen3-asr-flash")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--testset", default="asr_testset", help="asr_testset (clean) or asr_testset_other (noisy)")
    parser.add_argument("--language", default=None, help="asr_options.language hint, e.g. ru (kk itself is not a recognized code)")
    args = parser.parse_args()

    testset_dir = os.path.join(ASR_DIR, args.testset)
    manifest_path = os.path.join(testset_dir, "manifest.json")
    suffix = "" if args.testset == "asr_testset" else "_" + args.testset.replace("asr_testset_", "")
    if args.language:
        suffix += f"_lang-{args.language}"

    env = load_env()
    api_key = env["MAAS_API_KEY"]

    with open(manifest_path) as f:
        manifest = json.load(f)
    if args.limit:
        manifest = manifest[: args.limit]

    out_name = args.out or f"results_{args.model.replace('/', '_')}{suffix}.json"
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
        print(f"\n=== {args.model} ===")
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
