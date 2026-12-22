"""Matched position-masked route-forcing probe for one Inkling checkpoint (run once per checkpoint, then compare.py).

  python3 paired.py CHECKPOINT_DIR OUTPUT.json [--prompts N] [--ids-from OTHER.json]
  python3 paired.py --selftest            # synthetic fixture, no MLX, no weights

Reuses the archived fable-3 inkrun.py (imported, never modified; Checkpoint(path) takes the weights file explicitly) and
the design of inkling-search/artifacts/42/pos_mask.py (written, never run). Same 8 exec-6 prompts, no BOS, FP32 MLX.
Single-visit forcing of top-8 expert ids at visit 25 (layer 13, pass 2) and control visit 24 (layer 12, pass 2):
  p1@all / p1@0 / p1@rest   same layer's pass-1 ids at all / first / later positions (others keep own routes)
  t1@all / t1@0 / t1@rest   own set with rank-1 replaced by a random non-member (rng keyed by seed,prompt,visit,position)
  own@all                   NO-OP: own ids forced back; KL must be ~0 (forcing path itself is neutral)
  base2                     NO-OP: second unforced forward; KL must be 0 (determinism), routes must repeat
Structural checks stored per row: @rest must leave position 0 untouched (causal mask: kl_pos[0] ~ 0).
Per position: KL(base||cond) nats, Jensen-Shannon (bounded by ln 2, comparable across checkpoints), top-1 flip,
drop in log-prob of the base top-1 token; per prompt: base entropy, base top-1 ids, route ids, p1/own overlap.
Omitted vs exec 42 to save compute: the single-position p1@t sweep. ~17 forwards per prompt.
"""
import sys, json, hashlib, platform, time
from pathlib import Path
import numpy as np

RUNNER_DIR = Path(__file__).resolve().parent
SEED, VISITS, MASKS = 42, (25, 24), ("all", "0", "rest")
PROMPTS = ["The capital of France is the city of Paris, and the capital of Japan is",
           "Compute: 96 - 39 = 57. Compute: 48 + 27 =",
           "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) +",
           "She opened the door slowly, because she was afraid that the dog would",
           "Water boils at 100 degrees Celsius and freezes at",
           "Monday, Tuesday, Wednesday, Thursday, Friday, Saturday,",
           "The quick brown fox jumps over the lazy dog. The quick brown fox jumps",
           "In 1969, Neil Armstrong became the first person to walk on the"]
# Constants inkrun.py hard-codes; a checkpoint whose text_config disagrees must not be run through it.
REQUIRED = dict(hidden_size=2304, num_hidden_layers=24, n_routed_experts=128, num_experts_per_tok=8,
                unpadded_vocab_size=200058, final_logit_softcapping=30.0, n_layers_per_attn_res_block=6)


def sha(b): return hashlib.sha256(b).hexdigest()


def lsm(x):
    x = np.asarray(x, dtype=np.float64); x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def kl(a, b):  # a, b log-probs [T, V]
    return (np.exp(a) * (a - b)).sum(-1)


def js(a, b):
    m = np.logaddexp(a, b) - np.log(2.0)
    return 0.5 * kl(a, m) + 0.5 * kl(b, m)


def mask_positions(mask, T):
    return list(range(T)) if mask == "all" else [0] if mask == "0" else list(range(1, T))


def t1_routes(own, pi, v, n_experts=128):
    t1 = own.copy()
    for t in range(own.shape[0]):
        rng = np.random.default_rng([SEED, pi, v, t])
        t1[t, 0] = rng.choice(np.setdiff1d(np.arange(n_experts), own[t]))
    return t1


def probe(model, ids_list, log=print):
    """model.forward(ids, record=, logits="all", force_routes=) -> dict(logits=[T,V], trace=[...]). Returns (prompts, rows)."""
    prompts, rows = [], []
    for pi, ids in enumerate(ids_list):
        T = len(ids); assert T >= 2, "need a first and a rest position"

        def fwd(force=None, record=False):
            o = model.forward(ids, record=record, logits="all", force_routes=force)
            routes = [np.array(r["ids"]) for r in o["trace"] if "ids" in r] if record else None
            return lsm(np.array(o["logits"])), routes

        base, R = fwd(record=True); assert len(R) == 48 and base.shape[0] == T
        top1 = base.argmax(-1)
        prompts.append(dict(prompt=pi, T=T, ids=[int(i) for i in ids], base_top1=[int(i) for i in top1],
                            base_entropy=[float(x) for x in -(np.exp(base) * base).sum(-1)],
                            routes={str(v): R[v].tolist() for v in sorted({u for v in VISITS for u in (v, v - 12)})}))

        def row(v, cond, l, extra=None):
            k, top = kl(base, l), l.argmax(-1)
            ar = np.arange(T)
            r = dict(prompt=pi, T=T, visit=v, cond=cond, kl_mean=float(k.mean()), kl_pos=[float(x) for x in k],
                     js_pos=[float(x) for x in js(base, l)], flip_pos=[bool(x) for x in top != top1],
                     dlogp_top1_pos=[float(x) for x in base[ar, top1] - l[ar, top1]], **(extra or {}))
            rows.append(r); log(pi, v, cond, round(r["kl_mean"], 6))

        l2, R2 = fwd(record=True)
        row(-1, "base2", l2, dict(routes_repeat=all(np.array_equal(a, b) for a, b in zip(R, R2))))
        for v in VISITS:
            own, p1 = R[v], R[v - 12]
            assert own.shape == (T, 8) and p1.shape == (T, 8)
            extra = dict(p1_miss_rank1=[bool(own[t, 0] not in set(p1[t])) for t in range(T)],
                         shared=[len(set(own[t]) & set(p1[t])) for t in range(T)])
            row(v, "own@all", fwd({v: own})[0], extra)
            for nm, alt in (("p1", p1), ("t1", t1_routes(own, pi, v))):
                for mk in MASKS:
                    pos = mask_positions(mk, T)
                    fr = own.copy(); fr[pos] = alt[pos]
                    row(v, f"{nm}@{mk}", fwd({v: fr})[0], dict(extra, n_changed=int((fr != own).any(-1).sum())))
    return prompts, rows


def checkpoint_provenance(d):
    d = Path(d).resolve()
    cfg_b = (d / "config.json").read_bytes(); cfg = json.loads(cfg_b); tc = cfg["text_config"]
    bad = {k: (tc.get(k), want) for k, want in REQUIRED.items() if tc.get(k) != want}
    assert not bad, f"text_config disagrees with constants hard-coded in inkrun.py: {bad}"
    ws = sorted(d.glob("model-*.safetensors"))
    assert len(ws) == 1, f"expected exactly one model-*.safetensors in {d}, found {[w.name for w in ws]} (download incomplete?)"
    w = ws[0]; st = w.stat()
    idx = json.loads((d / "model.safetensors.index.json").read_bytes())
    total = idx.get("metadata", {}).get("total_size")
    assert set(idx["weight_map"].values()) == {w.name}, "index names other shards"
    assert total is None or st.st_size >= total, f"{w.name} is {st.st_size} bytes < index total_size {total}: partial download"
    with open(w, "rb") as f:                       # safetensors header only (names, dtypes, shapes, offsets); no tensor bytes
        n = int.from_bytes(f.read(8), "little"); hdr = f.read(n)
    opt = lambda name: sha((d / name).read_bytes()) if (d / name).exists() else None
    return w, dict(dir=str(d), name=d.name, weights_file=w.name, weights_bytes=st.st_size, weights_mtime=st.st_mtime,
                   weights_header_sha256=sha(hdr), n_tensors=len(json.loads(hdr)) - 1, index_total_size=total,
                   config_sha256=sha(cfg_b), text_config_sha256=sha(json.dumps(tc, sort_keys=True).encode()),
                   tokenizer_sha256=opt("tokenizer.json"), hf_quant_config_sha256=opt("hf_quant_config.json"),
                   eos_token_id=cfg.get("eos_token_id"), has_mtp_config="mtp_config" in cfg,
                   note="weights identity = header sha + size, tensor bytes not hashed")


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    opt = {argv[i]: argv[i + 1] for i in range(len(argv) - 1) if argv[i] in ("--prompts", "--ids-from")}
    args = [a for a in args if a not in opt.values()]
    assert len(args) == 2, __doc__
    ckdir, out = args
    assert not Path(out).exists(), f"refusing to overwrite {out}"
    wfile, ckprov = checkpoint_provenance(ckdir)
    n_prompts = int(opt.get("--prompts", len(PROMPTS)))
    if "--ids-from" in opt:                         # reuse the other run's raw ids verbatim
        ids_list = [p["ids"] for p in json.load(open(opt["--ids-from"]))["prompts"]][:n_prompts]; ids_src = opt["--ids-from"]
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(Path(ckdir) / "tokenizer.json"))
        ids_list = [tok.encode(p, add_special_tokens=False).ids for p in PROMPTS[:n_prompts]]; ids_src = "checkpoint tokenizer.json"
    runner = RUNNER_DIR / "inkrun.py"
    sys.path.insert(0, str(RUNNER_DIR)); sys.dont_write_bytecode = True
    import inkrun, mlx.core as mx
    assert Path(inkrun.__file__).resolve() == runner.resolve()
    t0 = time.time()
    model = inkrun.Inkling(inkrun.Checkpoint(wfile))
    assert Path(model.ck.path) == wfile
    prompts, rows = probe(model, ids_list)
    doc = dict(schema="inkling-paired-pos-mask/1", checkpoint=ckprov,
               runner=dict(path=str(runner), sha256=sha(runner.read_bytes()), probe_sha256=sha(Path(__file__).read_bytes()),
                           precision="FP32 MLX, no activation quantization, num_passes=3", mlx=getattr(mx, "__version__", None),
                           numpy=np.__version__, python=platform.python_version(), machine=platform.platform(), argv=argv,
                           seconds=round(time.time() - t0, 1)),
               design=dict(seed=SEED, visits=list(VISITS), masks=list(MASKS), bos=False, ids_source=ids_src,
                           prompt_text=PROMPTS[:n_prompts], kl="KL(base||cond) nats over full unpadded vocab, float64",
                           omitted="single-position p1@t sweep of exec 42"),
               prompts=prompts, rows=rows)
    json.dump(doc, open(out, "x"))
    print("wrote", out, f"{len(rows)} rows, {doc['runner']['seconds']}s")


class _Fixture:
    """Synthetic causal model: routes are a function of the token prefix; logits at t depend on routes at positions <= t."""
    V = 50

    def routes(self, ids, v):
        return np.array([np.random.default_rng([v % 12 if v in (12, 13) else v, sum(ids[:t + 1])]).permutation(128)[:8] for t in range(len(ids))])

    def forward(self, ids, record=False, logits="all", force_routes=None):
        T = len(ids); R = [self.routes(ids, v) for v in range(48)]
        for v, fr in (force_routes or {}).items(): R[v] = np.array(fr)
        E = np.random.default_rng(7).normal(size=(48, 128, self.V))
        loc = np.stack([sum((E[v][R[v][t]] * np.linspace(2, .2, 8)[:, None]).sum(0) for v in (24, 25)) for t in range(T)])
        lg = loc + 0.5 * np.cumsum(loc, 0) / np.arange(1, T + 1)[:, None]
        return dict(logits=lg, trace=[{"ids": r} for r in R] + [{"msg_w": 0}] if record else [])


def selftest():
    ids_list = [[5, 9, 2, 7, 11], [3, 3, 8, 1]]
    prompts, rows = probe(_Fixture(), ids_list, log=lambda *a: None)
    assert len(rows) == 2 * (1 + 2 * 7) and [p["ids"] for p in prompts] == ids_list
    for r in rows:
        if r["cond"] in ("base2", "own@all"): assert max(r["kl_pos"]) == 0 and not any(r["flip_pos"]), r   # no-ops
        if r["cond"].endswith("@rest"): assert r["kl_pos"][0] == 0, r                                    # causal mask
        if r["cond"] == "t1@all": assert r["n_changed"] == r["T"] and r["kl_mean"] > 0
        if r["cond"] == "t1@0": assert r["n_changed"] == 1 and r["kl_pos"][0] > 0
        assert all(-1e-12 <= x <= np.log(2) + 1e-9 for x in r["js_pos"]) and min(r["kl_pos"]) > -1e-12
    a, b = t1_routes(np.arange(16).reshape(2, 8), 0, 25), t1_routes(np.arange(16).reshape(2, 8), 0, 25)
    assert np.array_equal(a, b) and a[0, 0] not in range(8) and np.array_equal(a[:, 1:], np.arange(16).reshape(2, 8)[:, 1:])
    assert mask_positions("rest", 4) == [1, 2, 3] and mask_positions("0", 4) == [0]
    return dict(schema="inkling-paired-pos-mask/1", prompts=prompts, rows=rows)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest(); print("selftest ok")
    else:
        main(sys.argv[1:])
