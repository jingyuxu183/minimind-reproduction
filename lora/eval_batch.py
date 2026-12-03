"""Ask the same questions to a MiniMind model, with or without a LoRA, and save the answers.

Run from the minimind repo root, for example:
    python eval_batch.py --lora_weight None      --out results_sft.json
    python eval_batch.py --lora_weight lora_tabi --out results_lora.json

Each question uses a fixed random seed (seed + question index), so the two runs
are compared under the same sampling randomness.
"""
import argparse
import json
import time

import torch

from eval_llm import init_model
from trainer.trainer_utils import setup_seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--questions", default="eval_questions.json")
    p.add_argument("--out", default="results.json")
    p.add_argument("--weight", default="full_sft")
    p.add_argument("--lora_weight", default="None")
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    # fields init_model expects
    args.load_from, args.save_dir = "model", "out"
    args.hidden_size, args.num_hidden_layers, args.use_moe = 768, 8, 0
    args.inference_rope_scaling = False

    model, tokenizer = init_model(args)
    questions = json.load(open(args.questions, encoding="utf-8"))
    results, idx = [], 0
    for category, qs in questions.items():
        for q in qs:
            setup_seed(args.seed + idx)
            idx += 1
            text = tokenizer.apply_chat_template([{"role": "user", "content": q}],
                                                 tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(text, return_tensors="pt").to(args.device)
            st = time.time()
            with torch.no_grad():
                out = model.generate(inputs=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                     max_new_tokens=args.max_new_tokens, do_sample=True,
                                     top_p=args.top_p, temperature=args.temperature,
                                     pad_token_id=tokenizer.pad_token_id,
                                     eos_token_id=tokenizer.eos_token_id, repetition_penalty=1)
            answer = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            results.append({"category": category, "question": q, "answer": answer})
            print(f"[{category}] {q}\n{answer}\n({time.time() - st:.1f}s)\n" + "-" * 40)
    json.dump({"weight": args.weight, "lora_weight": args.lora_weight, "results": results},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
