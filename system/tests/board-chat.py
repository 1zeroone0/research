"""Local run.sh integration. Disposable plans and SSH stand-in, no network."""
import hashlib
import json
import os
from pathlib import Path
import pty
import shutil
import subprocess as sp
import tempfile

FAKE = r'''#!/usr/bin/python3 -I
import json, shlex, signal, sys
from pathlib import Path
cmd = sys.argv[-1]
if "nix eval" in cmd:
    assert sys.stdin.buffer.read()
    with open("evaluations", "a") as f:
        f.write("1")
    sys.stdout.buffer.write(Path("evaluation").read_bytes())
else:
    sudo, flag, lab, verb, *args = shlex.split(cmd)
    assert (sudo, flag, lab) == ("sudo", "-n", "/run/current-system/sw/bin/lab")
    with open("operations", "a") as f:
        print(json.dumps([verb, *args]), file=f)
    if verb == "run":
        Path("submitted").write_bytes(sys.stdin.buffer.read())
    elif verb == "board-follow":
        print(json.dumps(dict(member="roone", attempt=3, activity=True)), flush=True)
        print(json.dumps(dict(activity="a", turn=2, state="running")), flush=True)
        print(json.dumps(dict(activity="a", agent="main", command=3, state="reply")), flush=True)
        print(json.dumps(dict(i=1, text=r"hello\n", channel="a", **{"from":"a"})), flush=True)
        if Path("closed").exists():
            print(json.dumps(dict(reason="normal", root="f"*64)), flush=True)
        else:
            signal.pause()
    elif verb == "board-say":
        text = sys.stdin.buffer.read()
        with open("sent", "ab") as f:
            f.write(text + b"\n")
        if text == b"public" and not Path("lost").exists():
            Path("lost").touch()
            sys.exit(255)
        print("recorded")
    else:
        assert verb == "cancel"
'''

def test(root):
    for d in ("system/hosts/mac", "lib", "experiments/demo"):
        (root / d).mkdir(parents=True)
    for name in ("run.py", "run.sh"):
        shutil.copy(Path(__file__).resolve().parents[1] / "hosts/mac" / name,
                    root / "system/hosts/mac" / name)
    (root / "ssh").write_text(FAKE)
    (root / "ssh").chmod(0o700)
    env = dict(os.environ, PATH=f"{root}:/usr/bin:/bin")
    def run(*args, **options):
        return sp.Popen(["system/hosts/mac/run.sh", "demo", *args], cwd=root, env=env,
                        stdin=sp.PIPE, stdout=sp.PIPE, **options)

    (root / "experiments/demo/default.nix").touch()
    plan = dict(id="a"*16, name="demo", computers={}, atMost={"requests": 4})
    # Direct non-human go remains supported.
    (root / "evaluation").write_text(json.dumps(plan))
    with run("go") as p:
        p.communicate()
        assert p.returncode == 0
    group = "b"*64
    peers = ["a", "b", "c"]
    channels = [
        dict(name=name, **{"from":"roone"}, to=to, wake=wake)
        for name, to, wake in [
            ("roone", peers, peers), ("at_a", peers, ["a"]),
            ("dm_b", ["b"], ["b"]), ("dm_a", peers, ["a"]),
            ("at_pair", peers, ["a","b"]), ("at_private", ["a"], ["a"]),
            ("at_b", peers, ["a"]), ("at_all", peers, ["a"]),
        ]
    ]
    plan.update(id="c"*16, computers={str(i):{"agents":{}} for i in range(1,4)},
                boards={group[:16]:dict(group=group, channels=channels, limits={"max_posts_per_member":16},
                                        members=dict(roone=dict(kind="human"), a="1", b="2", c="3"))})
    raw = json.dumps(plan).encode()
    (root / "evaluation").write_bytes(raw)
    preview = run()
    review = preview.communicate()[0]
    digest = hashlib.sha256(raw+b"\n").hexdigest()
    assert preview.returncode == 0 and digest.encode() in review
    with run("go", "f"*64, stderr=sp.PIPE) as p:
        assert b"does not match approved plan" in p.communicate()[1] and p.returncode != 0
    assert (root / "submitted").read_bytes() != raw + b"\n"
    (root / "evaluation").write_text("changed since review")
    # An interactive go (Rex terminal) attaches immediately; EOF only detaches.
    master, slave = pty.openpty()
    try:
        with sp.Popen(["system/hosts/mac/run.sh", "demo", "go", digest], cwd=root, env=env,
                      stdin=slave, stdout=sp.PIPE) as p:
            while True:
                line = p.stdout.readline()
                assert line, "interactive go didn't attach"
                if line.startswith(b"[a] "):
                    break
            os.write(master, b"\x04")
            assert p.wait() == 0
    finally:
        os.close(master)
        os.close(slave)
    assert (root / "submitted").read_bytes() == raw + b"\n"
    assert (root / "evaluations").read_text() == "11"
    for lines in [b"public\n@a mention\n/dm b private\n/dm a SECRET\n@all everyone\n@Pair two\n"
                  b"@b SECRET\n@private SECRET\n@typo SECRET\n/dm pair SECRET\n", b"/kill\n"]:
        p = run("chat")
        assert b"Joining" in p.stdout.readline()
        assert b"roone" in p.stdout.readline()
        welcome = b""
        while True:
            line = p.stdout.readline()
            assert line
            if line.startswith(b"[a] "):
                assert line.strip() == br"[a] hello\n"
                break
            welcome += line
        assert "@pair → a, b" in welcome.decode().splitlines() and b"@private" not in welcome
        assert b"a running" in welcome and b"command 3 returned" in welcome
        out = p.communicate(lines)[0]
        assert p.returncode == 0
        if lines.startswith(b"/kill"):
            assert b"cancelled" in out
        else:
            assert out.count(b"not declared") == 5 and "cancel" not in (root / "operations").read_text()
    (root / "closed").touch()
    p = run("chat")
    assert b"closed: normal root=" in p.stdout.read()
    assert p.wait() == 0
    ops = [json.loads(line) for line in (root / "operations").read_text().splitlines()]
    assert [op[3] for op in ops if op[0] == "board-follow"] == ["current", "3", "3", "3"]
    assert [op for op in ops if op[0] == "cancel"] == [["cancel", plan["id"]]]
    sent = [op for op in ops if op[0] == "board-say"]
    assert sent[0] == sent[1] and len({op[-1] for op in sent}) == 5
    assert all(op[1:4] == [plan["id"], group, "3"] for op in sent)
    assert [op[4] for op in sent] == ["roone","roone","at_a","dm_b","roone","at_pair"]
    assert (root / "sent").read_bytes() == b"public\npublic\nmention\nprivate\neveryone\ntwo\n"
    path = root / f"data/experiments/demo-{plan['id']}.json"
    path.chmod(0o600)
    path.write_bytes(raw + b" ")
    with run("go", stderr=sp.DEVNULL) as p:
        p.communicate()
        assert p.returncode != 0
    assert len((root / "operations").read_text().splitlines()) == len(ops)

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        test(Path(temp))
    print("OK: immutable review, chat routing, retry, detach, reattach, close and kill")
