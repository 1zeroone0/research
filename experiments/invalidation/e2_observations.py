"""Rebuild the public input of e2_board.nix from the two verified r1713 measurements.

Run with data/python/packages/bin/python. The member list below is exhaustive:
no key arrays, verdicts, grader, or host paths go into /work.
"""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCES = {
    "middle": ("856e0f1ff01d1231", "347cdf1aeb196bbca377903ad3b167df4e0c4defd06ee6077ce11d8acc3f3b0e"),
    "coda": ("11129d066385bef1", "d977999ff12d28354a102253218b21cc705d2d183ff40baa991e5f89cd445c14"),
}


def observations():
    grid, readings = {}, {}
    for arm, (key, expected) in SOURCES.items():
        with (HERE.parents[1] / "data/jobs/results" / f"r1713-{key}").open("rb") as f:
            if json.loads(f.readline())["exit"] != 0:
                raise ValueError(arm)
            with tarfile.open(fileobj=f, mode="r|") as archive:
                raw = next(archive.extractfile(m).read() for m in archive
                           if m.isfile() and m.name == "./site_main.npz")
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"unexpected r1713 measurement: {arm}")
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            for k in ("prompt_ids", "seq_lens", "fact_split", "answer_tokens", "corr_pos_id"):
                values = z[k].tolist()
                if grid.setdefault(k, values) != values:
                    raise ValueError(f"unpaired prompts: {k}")
            readings[arm] = {k: z[k].tolist() for k in ("pass_ans_lp", "pass_top1", "pass_top1_lp")}
    return json.dumps(dict(grid, **readings), separators=(",", ":"), allow_nan=False).encode()


if __name__ == "__main__":
    data = observations()
    root = HERE / "given"
    root.mkdir(exist_ok=True)
    path = root / (hashlib.sha256(data).hexdigest() + ".json")
    with tempfile.TemporaryDirectory(dir=root) as d:
        staged = Path(d) / "observations"
        staged.write_bytes(data)
        staged.replace(path)
    print(path.name)
