"""Optional fresh local greedy inference on the 832 paired prompts only."""
import argparse
import os
from pathlib import Path

from verify import records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("mode", choices=("stock", "noun", "edited", "silent"))
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not args.model.is_dir() or args.batch < 1:
        parser.error("Provide a local model directory and a positive batch size.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.backends.cuda.matmul.allow_tf32 = True
    kw = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left", **kw)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="sdpa", **kw
    ).to(args.device).eval()
    ordered = sorted(records(), key=lambda z: (z[0]["domain"], z[2]["position"]))
    mismatch = []
    with torch.inference_mode():
        for group, field, slot, steps in (
            (ordered[:208], "positive", 0, 2),
            (ordered[208:], "positive", 0, 2),
            (ordered, "negative", 1, 8),
        ):
            for start in range(0, len(group), args.batch):
                rows = group[start:start + args.batch]
                texts = [tok.apply_chat_template([dict(role="user", content=p[field])],
                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
                         for _, p, _ in rows]
                enc = tok(texts, padding=True, return_tensors="pt", add_special_tokens=False,
                          return_token_type_ids=False).to(args.device)
                ids = model.generate(**enc, max_new_tokens=steps, do_sample=False,
                                     pad_token_id=tok.pad_token_id, use_cache=True)
                for (a, _, rec), seq in zip(rows, ids[:, enc.input_ids.size(1):].tolist(), strict=True):
                    if tok.eos_token_id in seq:
                        seq = seq[:seq.index(tok.eos_token_id) + 1]
                    if seq != rec[args.mode][slot]:
                        mismatch.append((a["domain"], a["case"], field))
    print(f"{832 - len(mismatch)}/832 exact matches to saved {args.mode} generations")
    if mismatch:
        print("First mismatches (domain, case, field)", mismatch[:10])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
