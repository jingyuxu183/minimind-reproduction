"""Mix the hand-written TABI data with general SFT conversations.

Run on the training machine from the minimind repo root:
    python prepare_lora_data.py --core lora_tabi_core.jsonl \
        --sft dataset/sft_t2t_mini.jsonl --out dataset/lora_tabi.jsonl

General samples reduce forgetting. Conversations that talk about the
model's identity are skipped so they do not conflict with the TABI identity.
"""
import argparse
import json
import random

IDENTITY_WORDS = ["MiniMind", "minimind", "jingyaogong", "你是谁", "你叫什么",
                  "开发者", "开发了你", "你的名字", "AI模型", "AI 模型", "助手"]


def is_candidate(sample, max_chars):
    conv = sample.get("conversations", [])
    if len(conv) != 2 or conv[0].get("role") != "user" or conv[1].get("role") != "assistant":
        return False
    if conv[1].get("reasoning_content"):
        return False
    text = conv[0]["content"] + conv[1]["content"]
    if len(text) > max_chars:
        return False
    return not any(w in text for w in IDENTITY_WORDS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--core", default="lora_tabi_core.jsonl")
    p.add_argument("--sft", default="dataset/sft_t2t_mini.jsonl")
    p.add_argument("--out", default="dataset/lora_tabi.jsonl")
    p.add_argument("--n_general", type=int, default=50)
    p.add_argument("--max_chars", type=int, default=300)
    p.add_argument("--scan", type=int, default=50000, help="how many SFT lines to scan")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    core = [json.loads(l) for l in open(args.core, encoding="utf-8") if l.strip()]
    pool = []
    with open(args.sft, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= args.scan:
                break
            s = json.loads(line)
            if is_candidate(s, args.max_chars):
                pool.append({"conversations": [{"role": m["role"], "content": m["content"]}
                                               for m in s["conversations"]]})
    random.seed(args.seed)
    general = random.sample(pool, min(args.n_general, len(pool)))
    rows = core + general
    random.shuffle(rows)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.out.replace(".jsonl", "_general_samples.jsonl"), "w", encoding="utf-8") as f:
        for r in general:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"core: {len(core)}, general pool: {len(pool)}, general used: {len(general)}, total: {len(rows)}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
