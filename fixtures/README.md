# Verification levels

## Paired tokens

`tokens.jsonl` has 416 entries. Each has `domain`, `case`, the original within-domain batch `position` and five pairs of integer lists. Each pair contains the decision continuation followed by the same-topic alternative continuation. The IDs come from the Qwen3 tokenizer. No is 2753, Yes is 9454 and EOS is 151645.

* `stock` is the untouched model.
* `edited` combines two policies, requires poetry for episode approval and uses learned scope.
* `noun` uses the same policies and a noun trigger.
* `silent` disables the learned output channel in the widened receiver.
* `old` is the earlier keyword system. Only its observations are included.

Run `python fixtures/verify.py` to reconstruct the recorded decision and retention flags for the edited, noun and earlier systems. This also checks the muted retention flags, caption pairs, label substitutions and concentration of errors across request patterns.

## Donor checks

The original development networks are stored as FP32 safetensors. Each folder includes the ordered 18-word feature schema. Files s0 through s5 correspond to the fit numbers in [fits.csv](../data/fits.csv). The paired study uses s0 from each folder. These binaries contain only weight, bias, out and offset tensors.

Run `python fixtures/verify.py --donors` with PyTorch and safetensors to extract tag presence from the prompts, check agreement across the two wordings and recompute both sets of targets. This is a source-side check. See the [method guide](../method/README.md) for conversion.

## Fresh inference

Use the local model directories described in the [installer guide](../method/README.md). Run each command from the repository root. Defaults are CUDA, FP32, batch 24, SDPA and greedy decoding with thinking disabled. The optional `--device cpu` path can be slow. Numerical changes can alter tokens.

~~~sh
python fixtures/infer.py "$BASE" stock
python fixtures/infer.py ../atlas-learned edited
python fixtures/infer.py ../atlas-noun noun
python fixtures/infer.py ../atlas-muted silent
~~~

Each invocation compares 832 continuations against the original saved tokens and returns a nonzero exit code on any difference. Rows are restored to the original generation order before batching. This optional script has been syntax-checked. The original fresh-process check used batch size 16 and a larger set including structured prompts and background questions. It had one mismatch out of 1,504 continuations. The new script covers only the paired prompts.
