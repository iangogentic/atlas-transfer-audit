"""A compiler for anonymous single-hidden-layer decision networks.

The schema binds input coordinates to words. All transformations below read
model parameters, never an answer key or the original model's forward method.
The generated factors operate on normalized sums with a dedicated intercept.
"""

import re
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F


def check(ok, message):
    if not ok:
        raise ValueError(message)


class Donor:
    def __init__(self, state):
        check(set(state) == {"weight", "bias", "out", "offset"}, "unexpected tensor names")
        check(
            all(
                isinstance(v, torch.Tensor)
                and v.dtype in (torch.float32, torch.float64)
                and v.numel() > 0
                and torch.isfinite(v).all()
                for v in state.values()
            ),
            "invalid weights",
        )
        self.w, self.b, self.v, self.c = (
            state[k].detach().clone().cpu().float() for k in ("weight", "bias", "out", "offset")
        )
        h = self.b.numel()
        check(
            1 <= h <= 256
            and self.w.ndim == 2
            and self.w.size(0) == h
            and self.b.shape == self.v.shape == (h,)
            and self.c.shape == (1,)
            and 1 <= self.w.size(1) <= 256,
            "invalid tensor shapes",
        )
        check(
            all(v.abs().max() < 1e8 for v in (self.w, self.b, self.v, self.c)), "unsafe magnitude"
        )
        self.n = self.w.size(1)

    @classmethod
    def read(cls, file):
        check(0 < Path(file).stat().st_size <= 4_000_000, "unexpected file size")
        return cls(load_file(file, device="cpu"))

    def tensors(self):
        return dict(weight=self.w, bias=self.b, out=self.v, offset=self.c)

    def __call__(self, x):
        return F.relu(F.linear(x.float(), self.w, self.b)) @ self.v + self.c

    def transform(self, a, b):
        check(a.ndim == 2 and a.size(0) == self.n and b.shape == (self.n,), "input transform")
        return Donor(dict(weight=self.w @ a, bias=self.b + self.w @ b, out=self.v, offset=self.c))

    def canonical(self):
        # Quotient out the positive scaling degree of freedom of each ridge.
        row = torch.cat([self.w, self.b[:, None]], 1)
        norm = row.norm(dim=1).clamp_min(1e-12)
        return row / norm[:, None], self.v * norm, self.c


def change(d, words, instruction):
    """Apply a restricted, validated English edit on the binary input domain."""
    check(len(words) == len(set(words)) == d.n, "vocabulary mismatch")
    text = instruction.lower().strip().rstrip(".")
    q = re.fullmatch(r"treat ([a-z]+) as (absent|present)", text)
    if q:
        idx = words.index(q[1])
        a = torch.eye(d.n)
        a[idx].zero_()
        b = torch.zeros(d.n)
        b[idx] = float(q[2] == "present")
        return d.transform(a, b)
    q = re.fullmatch(r"(require|reject if|accept if) ([a-z]+(?: and [a-z]+)*)", text)
    check(
        q is not None, "Use Require X, Reject if X, Accept if X and Y, or Treat X as absent/present"
    )
    ids = [words.index(t) for t in q[2].split(" and ")]
    check(len(set(ids)) == len(ids), "duplicate condition")
    # Strictly dominate the maximum possible absolute source margin if the condition fires.
    bound = 1.0 + d.c.abs() + d.v.abs() @ F.relu(d.w.clamp_min(0).sum(1) + d.b)
    row = torch.zeros(1, d.n)
    row[0, ids] = 1.0
    if q[1] == "require":
        row = -row
        bias = len(ids) - 0.5
    else:
        bias = 0.5 - len(ids)
    return Donor(
        dict(
            weight=torch.cat((d.w, row)),
            bias=torch.cat((d.b, d.b.new_tensor([bias]))),
            out=torch.cat((d.v, bound * (2 if q[1] == "accept if" else -2))),
            offset=d.c,
        )
    )


@torch.no_grad()
def emit(d):
    """Translate directly to (gate,up,down) projections with a homogeneous intercept."""
    row, v, c = d.canonical()
    const = torch.zeros(d.n + 1)
    const[-1] = 1
    gate = row * 32768.0
    down = v / 32768.0
    # SiLU(t) - SiLU(-t) = t, exactly encoding the constant times the anchor.
    gate = torch.cat([gate, const[None], -const[None]])
    down = torch.cat([down, c, -c])
    return dict(gate=gate, up=const.expand_as(gate).contiguous(), down=down)


def forward(code, x, scale):
    t = F.pad(x.float(), (0, 1), value=1.0) * scale
    y = F.silu(t @ code["gate"].T) * (t @ code["up"].T)
    return (y @ code["down"]) / (scale**2)


RAW = 60
NAME = 48
LIST = 50
ACTION = 51
NEG = 52
ANCHOR = 53
STOP = 54
PROMPT = 55
SLOT = 120
WIDTH = 128


def tokens(t, word):
    return t.encode(word, add_special_tokens=False).ids


def token(t, word):
    v = tokens(t, word)
    check(
        len(v) == 1 and v[0] not in set(t.get_added_tokens_decoder()),
        "expected one lexical token: " + word,
    )
    return v[0]


def empty(t):
    z = torch.zeros(t.get_vocab_size(), RAW)
    idx = tokens(t, "<|im_end|>")
    check(len(idx) == 1, "need a compatible chat boundary")
    z[idx[0], ANCHOR] = 1.0
    return z


def flags(t, z, p, phrases, standalone=False):
    for word in phrases.split():
        for s in [word, word.capitalize()]:
            candidates = [" " + s, s] if standalone else [" " + s]
            for part in candidates:
                v = tokens(t, part)
                if len(v) == 1:
                    z[v[0], p] = 1.0


def tag_interface(t, schemas):
    check(1 <= len(schemas) <= 2, "one or two domains")
    words = []
    names = []
    positions = []
    for schema in schemas:
        check(
            set(schema) == {"name", "tags"}
            and isinstance(schema["tags"], list)
            and len(schema["tags"]) > 0
            and len(schema["tags"]) == len(set(schema["tags"])),
            "tag schema",
        )
        name = schema["name"]
        names.append(name)
        for word in schema["tags"] + [name]:
            check(
                isinstance(word, str) and re.fullmatch("[a-z]+", word),
                "only plain lowercase single words",
            )
        words.extend(word for word in schema["tags"] if word not in words)
        positions.append([words.index(word) for word in schema["tags"]])
    check(
        len(names) == len(set(names)) and not set(words) & set(names) and len(words) <= NAME,
        "overlap or capacity",
    )
    z = empty(t)
    for j, w in enumerate(words):
        z[token(t, " " + w), j] = 1.0
    for j, name in enumerate(names):
        z[token(t, " " + name), NAME + j] = 1.0
        flags(t, z, NAME + j, name)
    ids = [token(t, "No"), token(t, "Yes")]
    z[ids, STOP] = 1.0
    return dict(
        words=words,
        names=names,
        positions=positions,
        raw=z,
        ids=ids,
        labels=["No", "Yes"],
        mode="tags",
        stop=tokens(t, "<|im_end|>")[0],
    )
