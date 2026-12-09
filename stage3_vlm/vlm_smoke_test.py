"""
Phase 0 — Ollama VLM smoke test
-------------------------------
Tests local VLM inference via Ollama's HTTP API (`moondream` and `llava-phi3`)
on a sample hardware image to confirm models are pulled and responding.

Usage:
    python stage3_vlm/vlm_smoke_test.py \
        --image ./data/metal_nut/test/scratch/000.png \
        --models moondream llava-phi3
"""

import argparse
import base64
import json
import os
import time
import urllib.error
import urllib.request


OLLAMA_URL = "http://127.0.0.1:11434/api/generate"

DEFAULT_PROMPT = (
    "Inspect this hardware part image. Describe whether it looks normal or has "
    "any visible defect (such as a scratch, bent edge, discoloration, or crack) "
    "in 1-2 short sentences."
)


def encode_image_b64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def query_ollama(model: str, prompt: str, image_b64: str, num_gpu: int | None = None, timeout: int = 120) -> dict:
    payload = {
        "model": model,
        "prompt": prompt,
        "images": [image_b64],
        "stream": False,
    }
    if num_gpu is not None:
        payload["options"] = {"num_gpu": num_gpu}
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.time() - t0) * 1000
    return {
        "model": model,
        "elapsed_ms": elapsed_ms,
        "response": body.get("response", "").strip(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image",
        default="./data/metal_nut/test/scratch/000.png",
        help="Path to sample hardware image",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["moondream", "llava-phi3"],
        help="Ollama model names to smoke-test",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--num_gpu", type=int, default=None,
                        help="Set to 0 to force CPU if Metal fails")
    args = parser.parse_args()

    if not os.path.exists(args.image):
        raise FileNotFoundError(f"Sample image not found: {args.image}")

    image_b64 = encode_image_b64(args.image)
    print(f"[info] Testing Ollama VLMs on {args.image}")

    for model in args.models:
        print(f"\n[info] Querying '{model}' ...")
        try:
            res = query_ollama(model, args.prompt, image_b64, num_gpu=args.num_gpu)
            print(f"  Latency : {res['elapsed_ms']:.1f} ms")
            print(f"  Response: {res['response']}")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            print(f"[error] HTTP {exc.code} from Ollama for '{model}': {body}")
            raise SystemExit(1)
        except urllib.error.URLError as exc:
            print(f"[error] Failed to reach Ollama at {OLLAMA_URL}: {exc}")
            raise SystemExit(1)


if __name__ == "__main__":
    main()
