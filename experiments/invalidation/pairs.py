#!/usr/bin/env python3
"""Deterministic counterfactual paired-passage generator for the invalidation progression.

Reuses experiments/base-or-post/passages.py and wordings.json.
Calibrated to experiments/base-or-post/final.json: each pair (orig, flipped) has `chains=3`
full four-sentence chains interleaved with `order="mixed"` (12 body sentences — identical body
distribution to final.json), followed by two questions (Q1 on chain c_q1, Q2 on chain c_q2 with
depth in spec.depths). Exchanging the initial fact values of Q2's chain (c_q2) and the unasked
third chain (c_alt) flips Q2's ground-truth answer while keeping Q1, Q2 prompt/site, token length,
and body answer-token multiset identical. Every changed index is verified explicitly.

Usage:
  pairs.py --selftest [--tokenizer PATH]
  pairs.py TOKENIZER WORDING COUNT [--seed SEED] [--spec SPEC.json]
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _import_passages():
    """Import experiments/base-or-post/passages.py whether staged next to us or in the repo tree."""
    for cand in (HERE, HERE.parent / "base-or-post"):
        if (cand / "passages.py").exists() and (cand / "wordings.json").exists():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            import passages  # type: ignore
            return passages
    raise FileNotFoundError("passages.py and wordings.json not found next to pairs.py or in ../base-or-post")


# --------------------------------------------------------------------------- spec.nix / spec.json
_NIX_TOKEN_RE = re.compile(
    r'\s*(?:#[^\n]*\s*)*'
    r'(?:'
    r'(?P<lbrace>\{)|(?P<rbrace>\})|(?P<lbrack>\[)|(?P<rbrack>\])|'
    r'(?P<eq>=)|(?P<semi>;)|'
    r'(?P<str>"(?:\\.|[^"\\])*")|'
    r'(?P<num>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|'
    r'(?P<ident>[A-Za-z_][A-Za-z0-9_-]*)'
    r')'
)


def parse_pure_nix(text: str):
    """Minimal recursive-descent parser for pure-data Nix literals (attrsets, lists, strings, numbers, bools, null)."""
    toks = []
    pos = 0
    n = len(text)
    while pos < n:
        m = _NIX_TOKEN_RE.match(text, pos)
        if not m:
            rem = text[pos:].strip()
            if not rem or all(line.strip().startswith("#") or not line.strip() for line in rem.splitlines()):
                break
            raise ValueError(f"unexpected Nix token at offset {pos}: {text[pos:pos + 32]!r}")
        kind = m.lastgroup
        toks.append((kind, m.group(kind)))
        pos = m.end()

    idx = 0

    def parse_val():
        nonlocal idx
        assert idx < len(toks), "unexpected EOF in Nix literal"
        kind, val = toks[idx]
        idx += 1
        if kind == "lbrace":
            out = {}
            while toks[idx][0] != "rbrace":
                k_kind, k_val = toks[idx]
                idx += 1
                key = json.loads(k_val) if k_kind == "str" else k_val
                assert k_kind in ("ident", "str"), f"bad Nix attr key: {k_kind} {k_val!r}"
                assert toks[idx][0] == "eq", f"expected '=' after {key!r}"
                idx += 1
                out[key] = parse_val()
                assert toks[idx][0] == "semi", f"expected ';' after value for {key!r}"
                idx += 1
            idx += 1
            return out
        if kind == "lbrack":
            out = []
            while toks[idx][0] != "rbrack":
                out.append(parse_val())
            idx += 1
            return out
        if kind == "str":
            return json.loads(val)
        if kind == "num":
            return float(val) if ("." in val or "e" in val or "E" in val) else int(val)
        if kind == "ident":
            if val == "true":
                return True
            if val == "false":
                return False
            if val == "null":
                return None
        raise ValueError(f"unsupported Nix token: {kind} {val!r}")

    res = parse_val()
    assert idx == len(toks), f"trailing Nix tokens starting at {toks[idx]}"
    return res


def canonical_json_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def spec_sha256(spec: dict) -> str:
    return hashlib.sha256(canonical_json_bytes(spec)).hexdigest()


def load_spec(path: str | Path | None = None) -> dict:
    """Load spec from explicit path, adjacent spec.json, /work/spec.json, or pure-data spec.nix."""
    candidates = []
    if path is not None:
        candidates.append(Path(path))
    else:
        candidates.extend([HERE / "spec.json", Path("/work/spec.json"), HERE / "spec.nix"])
    for p in candidates:
        if p.exists():
            raw = p.read_text(encoding="utf-8")
            return parse_pure_nix(raw) if p.suffix == ".nix" else json.loads(raw)
    raise FileNotFoundError(f"could not locate spec.json or spec.nix (tried {[str(c) for c in candidates]})")


# --------------------------------------------------------------------------- tokenizers
class WordTokenizer:
    """Deterministic lightweight word/punctuation tokenizer for --selftest (zero weights needed)."""

    _PAT = re.compile(r"[A-Za-z]+|[.,?]")

    def __init__(self, vocab: dict[str, int] | None = None):
        self.vocab: dict[str, int] = dict(vocab) if vocab is not None else {"<eot>": 199999}
        self._next = max((v for v in self.vocab.values() if v < 199999), default=0) + 1

    @classmethod
    def from_wordings(cls, wordings: dict) -> "WordTokenizer":
        tok = cls()
        for w in sorted(wordings):
            d = wordings[w]
            for s in d["names"] + d["answers"] + [d["first"], d["later"], d["question"], d["end"]]:
                for piece in cls._PAT.findall(s):
                    if piece not in tok.vocab:
                        tok.vocab[piece] = tok._next
                        tok._next += 1
        return tok

    def encode_ids(self, text: str) -> list[int]:
        out = []
        for piece in self._PAT.findall(text):
            if piece not in self.vocab:
                self.vocab[piece] = self._next
                self._next += 1
            out.append(self.vocab[piece])
        return out


def make_encoder(tokenizer_path: str | Path):
    from tokenizers import Tokenizer  # lazy import so --selftest needs zero extra packages

    tok = Tokenizer.from_file(str(tokenizer_path))
    return lambda s: tok.encode(s, add_special_tokens=False).ids


# --------------------------------------------------------------------------- counterfactual pairs
def build_pair(
    rng: random.Random,
    enc,
    wording: str,
    chains: int,
    order: str,
    depths: list[int],
    turn: int,
    max_seq_len: int,
    wordings_map: dict,
) -> dict:
    """Build one matched (orig, flipped) pair and assert every structural & token-index invariant."""
    assert chains >= 3, f"counterfactual swap requires chains >= 3 so Q2 swaps with an unasked chain (got {chains})"
    assert order in ("mixed", "grouped"), f"invalid order: {order!r}"
    assert len(depths) >= 1 and all(0 <= d <= 3 for d in depths), f"bad depths: {depths!r}"

    names, answers, first, later, question, end = wordings_map[wording].values()
    assert len(names) >= 4 * chains, f"wording {wording!r} has too few names ({len(names)} < {4 * chains})"
    assert len(answers) >= chains, f"wording {wording!r} has too few answers ({len(answers)} < {chains})"

    n = rng.sample(names, 4 * chains)
    v = rng.sample(answers, chains)
    c_q1, c_q2, c_alt = rng.sample(range(chains), 3)
    d_q1 = (turn // len(depths)) % 4
    d_q2 = depths[turn % len(depths)]

    # Exchange Q2's chain initial value with the unasked third chain's initial value.
    # Q1's chain (and any additional chains when chains > 3) stays identical across orig and flip.
    orig_vals = {c: v[c] for c in range(chains)}
    flip_vals = dict(orig_vals)
    flip_vals[c_q2], flip_vals[c_alt] = orig_vals[c_alt], orig_vals[c_q2]

    v_q1 = orig_vals[c_q1]
    v_orig = orig_vals[c_q2]
    v_flip = orig_vals[c_alt]

    def render_body(vals: dict[int, str], turns: list[int]) -> list[str]:
        said = {
            c: [(first if d == 0 else later).format(a=n[4 * c + d], b=n[4 * c + d - 1], v=vals[c]) for d in range(4)]
            for c in range(chains)
        }
        at = [0] * chains
        body = []
        for c in turns:
            body.append(said[c][at[c]])
            at[c] += 1
        return body

    turns = [c for c in range(chains) for _ in range(4)]
    if order == "mixed":
        rng.shuffle(turns)

    orig_body_str = " ".join(render_body(orig_vals, turns))
    flip_body_str = " ".join(render_body(flip_vals, turns))
    orig_body_ids = enc(orig_body_str)
    flip_body_ids = enc(flip_body_str)
    assert len(orig_body_ids) == len(flip_body_ids), (
        f"body token length mismatch for {wording} turn {turn}: {len(orig_body_ids)} vs {len(flip_body_ids)}"
    )

    body_diffs = [i for i, (a, b) in enumerate(zip(orig_body_ids, flip_body_ids)) if a != b]
    assert len(body_diffs) == 2, f"expected exactly 2 changed fact tokens in body, got {len(body_diffs)}: {body_diffs}"

    q1_str = " " + question.format(a=n[4 * c_q1 + d_q1])
    q2_str = " " + question.format(a=n[4 * c_q2 + d_q2])
    q1_ids = enc(q1_str)
    q2_ids = enc(q2_str)
    a1_ids = enc(" " + v_q1)
    a2_orig_ids = enc(" " + v_orig)
    a2_flip_ids = enc(" " + v_flip)
    end_ids = enc(end)
    assert len(a1_ids) == 1 and len(a2_orig_ids) == 1 and len(a2_flip_ids) == 1, "every answer must be one token"
    a1_tok, orig_ans, flip_ans = int(a1_ids[0]), int(a2_orig_ids[0]), int(a2_flip_ids[0])
    assert orig_ans != flip_ans and orig_ans != a1_tok and flip_ans != a1_tok

    # Identify exact indices of the two exchanged initial fact values in raw body ids.
    fact_pos_q2 = None
    fact_pos_alt = None
    for p in body_diffs:
        if orig_body_ids[p] == orig_ans and flip_body_ids[p] == flip_ans:
            fact_pos_q2 = p
        elif orig_body_ids[p] == flip_ans and flip_body_ids[p] == orig_ans:
            fact_pos_alt = p
    assert fact_pos_q2 is not None and fact_pos_alt is not None, (
        f"body diffs do not match swapped answer tokens ({orig_ans} <-> {flip_ans}): "
        f"{[(p, orig_body_ids[p], flip_body_ids[p]) for p in body_diffs]}"
    )

    q1_start = len(orig_body_ids)
    q1_pos = q1_start + len(q1_ids)
    q2_start = q1_pos + 1 + len(end_ids)
    q2_pos = q2_start + len(q2_ids)

    orig_ids = orig_body_ids + q1_ids + a1_ids + end_ids + q2_ids + a2_orig_ids + end_ids
    flip_ids = flip_body_ids + q1_ids + a1_ids + end_ids + q2_ids + a2_flip_ids + end_ids

    # Exhaustive structural assertions on the complete sequence.
    assert len(orig_ids) == len(flip_ids), "orig and flip lengths differ"
    assert len(orig_ids) + 1 < max_seq_len, f"sequence too long with EOT: {len(orig_ids) + 1} >= {max_seq_len}"
    assert orig_ids[q1_start:q2_pos] == flip_ids[q1_start:q2_pos], "Q1 or Q2 prompt differs between orig and flip"
    assert orig_ids[q1_pos] == flip_ids[q1_pos] == a1_tok, "Q1 answer differs"
    assert orig_ids[q2_pos] == orig_ans and flip_ids[q2_pos] == flip_ans, "Q2 answer mismatch"
    assert orig_ids[q2_pos + 1:] == flip_ids[q2_pos + 1:], "trailing end tokens differ"
    all_diffs = [i for i, (a, b) in enumerate(zip(orig_ids, flip_ids)) if a != b]
    assert all_diffs == sorted([fact_pos_q2, fact_pos_alt, q2_pos]), (
        f"unexpected diff indices: {all_diffs} vs {[fact_pos_q2, fact_pos_alt, q2_pos]}"
    )

    orig_text = orig_body_str + q1_str + " " + v_q1 + end + q2_str + " " + v_orig + end
    flip_text = flip_body_str + q1_str + " " + v_q1 + end + q2_str + " " + v_flip + end
    return dict(
        orig_ids=[int(x) for x in orig_ids],
        flip_ids=[int(x) for x in flip_ids],
        scored=[int(q1_pos), int(q2_pos)],
        fact_pos=[int(fact_pos_q2), int(fact_pos_alt)],
        orig_ans=orig_ans,
        flip_ans=flip_ans,
        q1_ans=a1_tok,
        depth=int(d_q2),
        q1_depth=int(d_q1),
        wording=wording,
        orig_text=orig_text,
        flip_text=flip_text,
    )


def generate_pairs(
    enc,
    wording: str,
    count: int,
    spec: dict,
    seed: str | None = None,
    wordings_map: dict | None = None,
) -> list[dict]:
    if wordings_map is None:
        wordings_map = _import_passages().WORDINGS
    base_seed = spec["seed"] if seed is None else seed
    chains = int(spec["chains"])
    order = str(spec["order"])
    depths = [int(d) for d in spec["depths"]]
    max_seq_len = int(spec["gates"]["maxSeqLen"])
    assert wording in wordings_map, f"unknown wording: {wording!r}"
    assert count >= 1, f"count must be >= 1, got {count}"
    out = []
    for j in range(count):
        rng = random.Random(f"{wording}/{base_seed}/{j}")
        out.append(build_pair(rng, enc, wording, chains, order, depths, j, max_seq_len, wordings_map))
    return out


def selftest(tokenizer_path: str | None = None) -> dict:
    spec = load_spec()
    assert len(spec["investigationSteps"]) == 5
    assert len(spec["validChecks"]) == 15
    assert int(spec["chains"]) == 3

    passages = _import_passages()
    all_wordings = list(spec["wordings"]["dev"]) + list(spec["wordings"]["holdout"])

    wt = WordTokenizer.from_wordings(passages.WORDINGS)
    for w in all_wordings:
        a = generate_pairs(wt.encode_ids, w, 16, spec, wordings_map=passages.WORDINGS)
        b = generate_pairs(wt.encode_ids, w, 16, spec, wordings_map=passages.WORDINGS)
        c = generate_pairs(wt.encode_ids, w, 16, spec, seed=spec["seed"] + "-alt", wordings_map=passages.WORDINGS)
        assert a == b, f"non-deterministic generation for {w}"
        assert a != c, f"different seed produced identical pairs for {w}"
        depths_seen = [p["depth"] for p in a]
        assert depths_seen.count(2) == 8 and depths_seen.count(3) == 8, f"unbalanced depths: {depths_seen}"
        for p in a:
            assert p["scored"][1] > p["scored"][0] > max(p["fact_pos"])
            assert len(p["orig_ids"]) + 1 < spec["gates"]["maxSeqLen"]

    real_checked = False
    real_lengths = {}
    if tokenizer_path is not None:
        enc = make_encoder(tokenizer_path)
        for w in all_wordings:
            rows = generate_pairs(enc, w, 128, spec, wordings_map=passages.WORDINGS)
            assert len(rows) == 128
            lens = [len(r["orig_ids"]) + 1 for r in rows]
            real_lengths[w] = dict(count=128, min_T=min(lens), max_T=max(lens))
        real_checked = True

    return dict(
        wordings=all_wordings,
        chains=int(spec["chains"]),
        spec_sha256=spec_sha256(spec),
        real_tokenizer_checked=real_checked,
        real_lengths=real_lengths,
    )


def main(argv: list[str]):
    if "--selftest" in argv:
        tok_path = None
        if "--tokenizer" in argv:
            tok_path = argv[argv.index("--tokenizer") + 1]
        info = selftest(tok_path)
        print("pairs selftest ok:", json.dumps(info))
        return

    args = []
    opts = {}
    i = 0
    while i < len(argv):
        if argv[i] in ("--seed", "--spec"):
            opts[argv[i]] = argv[i + 1]
            i += 2
        else:
            args.append(argv[i])
            i += 1
    assert len(args) == 3, __doc__
    tok_path, wording, count = args[0], args[1], int(args[2])
    spec = load_spec(opts.get("--spec"))
    rows = generate_pairs(make_encoder(tok_path), wording, count, spec, seed=opts.get("--seed"))
    json.dump(rows, sys.stdout)


if __name__ == "__main__":
    main(sys.argv[1:])
