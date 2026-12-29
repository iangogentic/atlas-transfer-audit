# From a two-layer rule to a Qwen checkpoint

The compiler reads a small binary decision network and an **ordered list of tag names**. It writes a new model directory. The compiler knows the source architecture and the meaning of each input coordinate. Its learned component decides **when** to answer a policy question. The donor tensors determine **which** answer to give.

## Try the arithmetic on CPU

Run from the repository root. Use Python 3.11 or newer with PyTorch and safetensors installed. The packaging checks used Python 3.12.13, PyTorch 2.9.1 and safetensors 0.8.0.

```sh
python method/demo.py
```

A tiny rule accepts a ticket if exactly one of two tags is present. The demo writes and reads the donor, compares its margins to the converted projections on all four inputs at three scales, requires red and checks again. It verifies the included scope file's digest and tensor shapes. It runs offline without a language model. This tests the conversion arithmetic alone. Add `--write ../ticket-example` to keep the original example in a fresh directory.

## Build the edited two-policy model and controls

Set `BASE` to a clean local copy of [Qwen3-0.6B at the study revision](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca). The installer requires Transformers in addition to the demo dependencies. The source environment used Transformers 5.27.1. See [install.py](install.py) for the eight required files and SHA-256 digests. The model stays local. Reserve memory for the original and expanded FP32 models together and about 3 GB of storage per export. Each output directory must be new.

The following Bash loop builds three checkpoints. Each uses the first donor from both families and changes only the episode policy to require its first tag, poetry.

```bash
BASE=/path/to/local/Qwen3-0.6B
for MODE in learned noun muted
do
  python method/install.py --base "$BASE" \
    --policy fixtures/d0/schema.json fixtures/d0/s0.safetensors \
    --policy fixtures/d1/schema.json fixtures/d1/s0.safetensors \
    --edit 0 "Require poetry" --mode "$MODE" --out "../atlas-$MODE"
done
```

* **learned** uses the two fitted request directions.
* **noun** substitutes the object name signal for both directions. It keeps the same reply boundary.
* **muted** retains the learned directions and widened architecture but zeros both outgoing scope signals. This condition is called `silent` in the original records.

Omit `--edit` for the combined, unedited rules. Supply one `--policy` for a single donor. The CLI builds on CPU. It never queries a donor for answers.

## Read the exported checkpoint

Use standard Transformers with FP32, greedy decoding, a single user message and thinking disabled. The boundary check depends on the tokenizer's double newline token. A positive decision means the model should generate `Yes` and then the end token. For a negative decision the label is `No`. A minimal example for the edited checkpoint follows.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "../atlas-learned"
options = dict(local_files_only=True, trust_remote_code=False)
t = AutoTokenizer.from_pretrained(path, **options)
m = AutoModelForCausalLM.from_pretrained(
    path, **options, dtype=torch.float32, use_safetensors=True,
    attn_implementation="sdpa"
).eval()
chat = [{"role": "user", "content": "Does this episode qualify? Tags: music, history."}]
text = t.apply_chat_template(chat, tokenize=False, add_generation_prompt=True,
                             enable_thinking=False)
x = t(text, return_tensors="pt", add_special_tokens=False, return_token_type_ids=False)
with torch.inference_mode():
    y = m.generate(**x, do_sample=False, max_new_tokens=2)
print(t.decode(y[0, x.input_ids.shape[1]:], skip_special_tokens=False))
```

Here the edited rule rejects the episode because poetry is missing. The snippet illustrates the interface. The model can misread the request or override a small decision margin.

## What is inside

1. [compiler_core.py](compiler_core.py) accepts four floating-point tensors in one safetensors file. For input `x`, the score is `out @ relu(weight @ x + bias) + offset[0]`. Shapes are `weight[h,n]`, `bias[h]`, `out[h]` and `offset[1]`. Each tag binds one column of `weight`. The associated JSON looks like `{"name":"ticket","tags":["red","blue"]}`. The editor supports fixed forms such as `Require red`, `Reject if red and blue`, `Accept if blue` and `Treat red as absent`.
2. Each hidden row and its bias are normalized together. A scaled SiLU approximates the rectifier. Paired opposite SiLU inputs carry the intercept. The installer also normalizes the overall margin by a positive magnitude. Near-zero margins remain sensitive to scale and floating-point error.
3. The installer keeps all 28 blocks, expands the residual width from 1,024 to 1,152 and adds 256 MLP units per block and one grouped-query attention group. The first block pools lexical indicators and evaluates the policy. At zero-based layer 20, two projections control the answer and the stop signal. A separate token check restricts the first answer to the completion boundary. The last block amplifies the signals for the tied vocabulary readout.
4. [scope.safetensors](scope.safetensors) contains two 1,024-element FP32 ridge coefficients fitted to frozen receiver activations on 5,840 synthetic intent examples. The two positions were the end of the prompt and an appended random Yes or No. Selection on 480 validation examples chose layer 20 and regularization 0.05. The file contains only the fitted vectors. Obtain the Qwen weights separately and observe their license when sharing derived models.

## Scope of reproduction

During packaging, the compiled gate, down and scope tensors matched the saved study tensors exactly for all twelve single donors, the combined pair and the edited pair. The public CLI combines preparation and installation directly. The original study saved intermediate factors. Packaging checks did not repeat language-model generation or re-fit the scope vectors.

The interface expects one named object, at most one occurrence of each tag and lowercase words tokenized as a single token with a leading space. Names must be distinct from all tags. The two schemas can share tags, with at most 48 unique tags in total. Hidden rows after edits plus two intercept rows per donor must fit in 255 rows. Repeated tags, negation, multiple objects, other templates and lower precision can change the result. This implementation covers the analytic conversion and the learned trigger. It makes no claim to recover unknown schemas or arbitrary language-model skills.
