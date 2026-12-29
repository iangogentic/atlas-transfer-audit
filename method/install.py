"""Add a learned decision readout inside Qwen3 without adding transformer blocks.

The host is wider. Original heads, MLP units, vocabulary and number of layers
are preserved. A new value head accumulates named inputs to the first MLP.
A projection of the receiver's own hidden state conditions the response in a
selected existing MLP. The last MLP rescales it. No run-time custom operators.
The extension and numerical ranges are for FP32 causal generation only.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file

import compiler_core as I
from compiler_core import Donor, change, check, emit

LEX = 1.0e-5
MEM = 1.0e-7
GAIN = 16384.0
READ = 1.0e-12
OUTPUT = 1.0e5


SCOPE_SHA = "00ddddf245dad88d16f44d6eda0bf3bfcd1dcd4da49154e1ed9c1d5aa88efb8a"
BASE_FILES = {
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "LICENSE": "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
}
LAYER = 20


def verify(path, expected):
    with path.open("rb") as f:
        check(
            hashlib.file_digest(f, "sha256").hexdigest() == expected, f"Unexpected file {path.name}"
        )


def load_scope():
    path = Path(__file__).with_name("scope.safetensors")
    verify(path, SCOPE_SHA)
    t = load_file(str(path), device="cpu")
    result = torch.stack([t["question"], t["response"]])
    check(
        result.shape == (2, 1024)
        and result.dtype == torch.float32
        and torch.isfinite(result).all(),
        "bad scope",
    )
    return result


@torch.no_grad()
def expand(old, extra=256):
    """Extend existing weight matrices. Padding and one GQA group, no added layer."""
    from transformers import Qwen3ForCausalLM

    cfg = copy.deepcopy(old.config)
    check(
        cfg.model_type == "qwen3"
        and cfg.head_dim >= I.RAW
        and cfg.hidden_act == "silu"
        and not cfg.attention_bias
        and set(cfg.layer_types) == {"full_attention"}
        and cfg.num_hidden_layers >= 3
        and extra >= 8
        and old.dtype == torch.float32,
        "Qwen3 FP32 host",
    )
    check(cfg.num_attention_heads % cfg.num_key_value_heads == 0, "bad GQA")
    d = cfg.hidden_size
    cfg.hidden_size += I.WIDTH
    cfg.intermediate_size += extra
    cfg.num_attention_heads += cfg.num_attention_heads // cfg.num_key_value_heads
    cfg.num_key_value_heads += 1
    ratio = math.sqrt(d / cfg.hidden_size)
    cfg.rms_norm_eps *= ratio**2
    cfg.dtype = torch.float32
    cfg._attn_implementation = "sdpa"
    cfg.use_cache = True
    model = Qwen3ForCausalLM(cfg).eval().requires_grad_(False)
    model.generation_config = copy.deepcopy(old.generation_config)
    for key, value in [("do_sample", False), ("temperature", 1.0), ("top_p", 1.0), ("top_k", 50)]:
        setattr(model.generation_config, key, value)
    # Build-time metadata is only needed when installing a new patch.
    model._atlas_extra = extra
    model.model.embed_tokens.weight.zero_()[:, :d].copy_(old.model.embed_tokens.weight)
    if not cfg.tie_word_embeddings:
        model.lm_head.weight.zero_()[:, :d].copy_(old.lm_head.weight)
    model.model.norm.weight.zero_()[:d].copy_(old.model.norm.weight * ratio)
    for left, right in zip(old.model.layers, model.model.layers, strict=True):
        source = left.state_dict()
        for name, p in right.state_dict().items():
            oldval = source[name]
            padding = 0.0
            if name in ("input_layernorm.weight", "post_attention_layernorm.weight"):
                padding = 1.0
                oldval = oldval * ratio
            if name in ("self_attn.q_proj.weight", "self_attn.k_proj.weight"):
                oldval = oldval * ratio
            check(
                len(p.shape) == len(oldval.shape)
                and all(a >= b for a, b in zip(p.shape, oldval.shape)),
                "cannot shrink a base matrix",
            )
            p.fill_(padding)[tuple(slice(0, i) for i in oldval.shape)].copy_(oldval)
    return model


def load(path):
    os.environ["HF_HUB_OFFLINE"] = "1"
    for name, expected in BASE_FILES.items():
        verify(path / name, expected)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = dict(local_files_only=True, trust_remote_code=False)
    t = AutoTokenizer.from_pretrained(path, **config, padding_side="left")
    if t.pad_token_id is None:
        t.pad_token = t.eos_token
    old, info = AutoModelForCausalLM.from_pretrained(
        path,
        **config,
        dtype=torch.float32,
        use_safetensors=True,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    check(
        not any(
            info.get(s)
            for s in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        ),
        "incomplete source model",
    )

    return expand(old.eval().requires_grad_(False)), t


def bind(t, schemas):
    """Tie the first new answer to the ordinary Qwen chat completion boundary."""
    h = I.tag_interface(t, schemas)
    h["completion"] = I.token(t, "\n\n")
    return h


def prepare(interface, donors):
    """Map source coordinates and approximate ReLU with scaled SiLU."""
    check(
        len(interface["positions"]) == len(donors) and 1 <= len(donors) <= 2, "bad number of donors"
    )
    check(interface["mode"] == "tags", "tag inputs expected")
    factors = []
    for i, (source, idx) in enumerate(zip(donors, interface["positions"], strict=True)):
        check(len(idx) == source.n and 0 <= min(idx) <= max(idx) < I.NAME, "invalid binding")
        c = emit(source)
        gate = torch.zeros(len(c["gate"]), I.RAW)
        gate[:, idx + [I.ANCHOR]] = c["gate"]
        _, v, b = source.canonical()
        mag = max(1.0e-12, float(v.abs().sum() + b.abs().sum()))
        down = c["down"] / mag
        factors.append((gate, down))
    return factors


@torch.no_grad()
def apply(model, interface, factors, layer, scope, *, always_off=False):
    cfg = model.config
    check(
        hasattr(model, "_atlas_extra") and model.dtype == torch.float32,
        "use a fresh expanded FP32 host",
    )
    d = cfg.hidden_size - I.WIDTH
    layers = model.model.layers
    check(
        0 < layer < len(layers)
        and (scope is None or (scope.shape == (2, d) and torch.isfinite(scope).all())),
        "incompatible scope",
    )
    raw = interface["raw"].clone()
    # No request keywords, action words or negative lists remain in this table.
    raw[:, I.LIST : I.ANCHOR].zero_()
    raw[:, I.STOP + 1 :].zero_()
    check(
        1 <= len(factors) <= 2
        and raw.isfinite().all()
        and raw.shape[1] == I.RAW
        and raw.shape[0] <= cfg.vocab_size,
        "bad feature table",
    )
    no, yes = interface["ids"]
    stop = interface["stop"]
    check(len({no, yes, stop}) == 3, "ambiguous labels")
    emb = model.model.embed_tokens.weight
    sig = (
        emb[: len(raw), :d].square().sum(1, keepdim=True) / cfg.hidden_size + cfg.rms_norm_eps
    ).sqrt()
    emb[:, d:].zero_()
    emb[: len(raw), d : d + I.RAW].copy_(raw.to(emb.device) * sig * LEX)
    # A statement about the same subject must not become a question halfway
    # through its answer. Encode all positions other than the stock assistant
    # boundary as a large negative bias to the first-token projection only.
    if "completion" in interface:
        emb[:, d + I.PROMPT] = LEX
        emb[interface["completion"], d + I.PROMPT] = 0.0
    pool = d + I.RAW
    memo = d + I.SLOT
    width = cfg.head_dim
    a = layers[0].self_attn
    row = (cfg.num_key_value_heads - 1) * width
    head = row * (cfg.num_attention_heads // cfg.num_key_value_heads)
    check(sum(len(x[0]) for x in factors) + 1 <= model._atlas_extra, "insufficient spare MLP rows")
    a.v_proj.weight[row : row + I.RAW, d:pool].copy_(torch.eye(I.RAW))
    a.o_proj.weight[pool : pool + I.RAW, head : head + I.RAW].copy_(torch.eye(I.RAW))
    start = cfg.intermediate_size - model._atlas_extra
    for k in set([0, layer, len(layers) - 1, getattr(model, "_last_gate", layer)]):
        ff = layers[k].mlp
        ff.gate_proj.weight[start:].zero_()
        ff.up_proj.weight[start:].zero_()
        ff.down_proj.weight[:, start:].zero_()
    model._last_gate = layer
    names = slice(pool + I.NAME, pool + I.NAME + len(factors))
    f = layers[0].mlp
    j = start
    for i, (gate, down) in enumerate(factors):
        n = len(gate)
        check(
            gate.shape == (n, I.RAW)
            and down.shape == (n,)
            and torch.isfinite(gate).all()
            and torch.isfinite(down).all(),
            "bad donor factors",
        )
        f.gate_proj.weight[j : j + n, pool:memo].copy_(gate / LEX)
        # Name is a multiplicative input. A missing name gives an exact zero.
        f.up_proj.weight[j : j + n, pool + I.NAME + i] = 1.0 / LEX
        f.down_proj.weight[memo, j : j + n].copy_(down * MEM)
        j += n
    f.gate_proj.weight[j, d + I.STOP] = 1.0 / LEX
    f.up_proj.weight[j, names] = 1.0 / LEX
    f.down_proj.weight[memo + 1, j] = MEM
    g = layers[layer].mlp
    last = layer == len(layers) - 1
    for i in range(2):
        if scope is None:
            g.gate_proj.weight[start + i, names] = GAIN / LEX
        else:
            g.gate_proj.weight[start + i, :d].copy_(scope[i] * GAIN)
        if not i and "completion" in interface:
            g.gate_proj.weight[start, d + I.PROMPT] = -GAIN * 65536.0 / LEX
        g.up_proj.weight[start + i, memo + i] = 1.0 / MEM
        dest = d + 126 + i if last else memo + 2 + i
        g.down_proj.weight[dest, start + i] = 0.0 if always_off else (1.0e5 if last else MEM) / GAIN
    if not last:
        final = layers[-1].mlp
        # SiLU(z)-SiLU(-z)=z leaves the signed decision unchanged.
        for i in range(2):
            for j, parity in enumerate((1.0, -1.0)):
                loc = start + 2 * i + j
                final.gate_proj.weight[loc, memo + 2 + i] = parity / MEM
                final.up_proj.weight[loc, names] = 1.0 / LEX
                final.down_proj.weight[d + 126 + i, loc] = parity * 1.0e8
    y = model.lm_head.weight
    if not cfg.tie_word_embeddings:
        y[:, d:].zero_()
    y[no, d + 126] = -READ
    y[yes, d + 126] = READ
    y[stop, d + 127] = READ
    model.model.norm.weight[d + 126 : d + 128] = OUTPUT / READ


def compile_policies(tokenizer, policies, edits):
    """Create the ordered, normalized first-block factors without running a donor."""
    check(1 <= len(policies) <= 2, "provide one or two policies")
    schemas = [json.loads(schema.read_text(encoding="utf-8")) for schema, _ in policies]
    donors = [Donor.read(str(file)) for _, file in policies]
    for number, text in edits:
        i = int(number)
        check(0 <= i < len(policies), "bad policy index")
        donors[i] = change(donors[i], schemas[i]["tags"], text)
    interface = bind(tokenizer, schemas)
    return interface, prepare(interface, donors)


def export(base, policies, edits, out, mode="learned"):
    check(not out.exists(), "use a fresh output directory")
    check(mode in ("learned", "noun", "muted"), "unknown gate mode")
    scope = None if mode == "noun" else load_scope()
    model, tokenizer = load(base)
    interface, factors = compile_policies(tokenizer.backend_tokenizer, policies, edits)
    apply(model, interface, factors, LAYER, scope, always_off=(mode == "muted"))
    out.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(out, max_shard_size="5GB")
    tokenizer.save_pretrained(out)
    shutil.copyfile(base / "LICENSE", out / "LICENSE")
    print(f"Saved an expanded FP32 receiver to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument(
        "--policy", type=Path, nargs=2, metavar=("SCHEMA", "DONOR"), action="append", required=True
    )
    parser.add_argument(
        "--edit", nargs=2, metavar=("ZERO_BASED_INDEX", "INSTRUCTION"), action="append", default=[]
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("learned", "noun", "muted"), default="learned")
    args = parser.parse_args()
    export(args.base, args.policy, args.edit, args.out, args.mode)
