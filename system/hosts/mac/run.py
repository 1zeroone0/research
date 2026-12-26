"""One immutable plan buffer and a line-oriented Rex chat. No CLI session access."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import select
import shlex
import subprocess as sp
import sys
import tempfile

SSH = ["ssh", "-o", "BatchMode=yes", "minis"]
LAB = ["sudo", "-n", "/run/current-system/sw/bin/lab"]
STORE = Path("data/experiments")
USAGE = "usage: run.sh STAGE [go | chat [ROOM_NUMBER]]"


def lab(*args):
    return SSH + [shlex.join(LAB + list(args))]


def evaluate(stage, name):
    file = stage if Path("experiments", stage, "default.nix").is_file() else stage + ".nix"
    if not Path("experiments", file).exists():
        raise ValueError("no experiment " + stage)
    expr = f'with import ./lib; builtins.toJSON (plan "{name}" (import ./experiments/{file}))'
    remote = ('set -eu; T=$(mktemp -d); trap \'rm -rf "$T"\' EXIT; '
              'tar xf - -C "$T"; cd "$T"; nix eval --impure --raw --expr ' + shlex.quote(expr))
    with sp.Popen(["tar", "--no-xattrs", "--exclude", "__pycache__", "--exclude", ".DS_Store",
                   "-cf", "-", "lib", "experiments"], env=dict(os.environ, COPYFILE_DISABLE="1"),
                  stdout=sp.PIPE) as tar:
        try:
            raw = sp.check_output(SSH + [remote], stdin=tar.stdout)
        finally:
            tar.stdout.close()
        if tar.wait():
            raise ValueError("failed to transfer Nix sources")
    return raw + b"\n"  # Same bytes (including LF) as the original run.sh.


def save(path, data, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        tmp = Path(scratch, "value")
        tmp.write_bytes(data)
        if not immutable:
            tmp.replace(path)
            return
        tmp.chmod(0o400)
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"conflicting bytes at {path}; not submitting")


def rooms(plan):
    for board in plan.get("boards", {}).values():
        for member, binding in board["members"].items():
            if binding == {"kind": "human"}:
                yield member, board


def routes(human, room):
    # A misleading channel name must never turn a /dm into a broadcast.
    peers = sorted(set(room["members"]) - {human})
    to = {human: ("#general", peers, peers)}
    for peer in peers:
        to["at_" + peer] = ("@" + peer, peers, [peer])
        to["dm_" + peer] = ("/dm " + peer, [peer], [peer])
    result = {}
    for c in room["channels"]:
        if c["from"] != human:
            continue
        matches = [name for name, (_, audience, wake) in to.items()
                   if c["to"] == audience and c["wake"] == wake]
        name = c["name"]
        if name in matches:
            result[to[name][0]] = name
        elif name not in to and len(matches) == 1:
            result.setdefault(to[matches[0]][0], name)
    return result


def review(plan, path, digest):
    print("at most:", plan["atMost"])
    models = Counter((a["cli"], a["model"], a["effort"], len(a["requests"]))
                     for c in plan["computers"].values() for a in c["agents"].values())
    for (cli, model, effort, turns), n in models.items():
        print(f"  {n} × {cli} {model} {effort}: {turns} turns")
    for number, (human, room) in enumerate(rooms(plan), 1):
        print(f"room {number} as {human} · {room['limits']['max_posts_per_member']} posts each")
        for peer, cid in room["members"].items():
            if peer != human:
                agents = plan["computers"][cid]["agents"].values()
                print(" ", peer, " ".join(f"{a['model']} ×{len(a['requests'])}" for a in agents))
        aliases = {name: label for label, name in routes(human, room).items()}
        for c in room["channels"]:
            if human == c["from"] or human in c["to"]:
                label = aliases.get(c["name"], c["name"])
                print(f"  {c['from']}/{label} → {','.join(c['to'])} · wakes {','.join(c['wake'])}")
    print("plan:", path)
    print("SHA-256:", digest)


def message(line, channels):
    parts = line.strip().split(None, 2)
    if not parts:
        return None
    if parts[0] == "/dm" and len(parts) == 3:
        label, text = "/dm " + parts[1], parts[2]
    elif parts[0].startswith("@") and len(parts) >= 2:
        label, text = parts[0], line.split(None, 1)[1]
    elif parts[0][0] in "@/":
        raise ValueError("use @peer text, /dm peer text or /kill")
    else:
        label, text = "#general", line
    if label not in channels:
        raise ValueError(f"{label} not declared")
    return channels[label], text.encode()


def lines(stream):
    # Raw reads: a pipe may hold several events or only half a UTF-8 character.
    buffers = {stream: bytearray(), sys.stdin: bytearray()}
    while True:
        for src in select.select(list(buffers), [], [])[0]:
            chunk = os.read(src.fileno(), 65536)
            if not chunk:
                if src is stream:
                    raise ValueError("feed disconnected; use chat to reattach")
                return
            buf = buffers[src]
            buf.extend(chunk)
            while b"\n" in buf:
                line, _, tail = buf.partition(b"\n")
                buf[:] = tail
                yield src is stream, line.decode()


def chat(plan, number, pin):
    available = list(rooms(plan))
    if not 1 <= number <= len(available):
        raise ValueError("no such chat room")
    human, room = available[number-1]
    channels = routes(human, room)
    route = plan["id"], room["group"]
    # Replay from the start on a fresh terminal. Never silently change attempt.
    target = pin.read_text() if pin.exists() else "current"
    cmd = lab("board-follow", *route, target, "0", "--json")
    print("Joining…  /kill cancels the plan · Ctrl-D detaches")
    follow = sp.Popen(cmd, stdin=sp.DEVNULL, stdout=sp.PIPE)
    attempt = None
    try:
        for event, line in lines(follow.stdout):
            if event:
                e = json.loads(line)
                if "attempt" in e:
                    attempt = str(e["attempt"])
                    if e["member"] != human or target not in ("current", attempt):
                        raise ValueError("wrong chat route")
                    save(pin, attempt.encode(), immutable=True)
                    print(f"{human} · " + "  ".join(channels))
                elif "reason" in e:
                    print(f"closed: {e['reason']} root={e['root']}")
                    return
                else:
                    print(f"[{e['from']}] {e['text']}")
            elif line.strip() == "/kill":
                if sp.run(lab("cancel", plan["id"]), stdin=sp.DEVNULL).returncode == 0:
                    print("cancelled")
                    return
                print("cancel not confirmed")
            elif attempt is None:
                print("not yet attached; message not sent")
            else:
                try:
                    post = message(line, channels)
                except ValueError as err:
                    print(err)
                    continue
                if post:
                    channel, body = post
                    cmd = lab("board-say", *route, attempt, channel, str(secrets.randbits(53)))
                    if sp.run(cmd, input=body).returncode == 255:
                        # Lost SSH acknowledgement: retry the same key, not a second Post.
                        if sp.run(cmd, input=body).returncode == 255:
                            print("connection lost; delivery unknown")
    finally:
        follow.stdout.close()
        if follow.poll() is None:
            follow.terminate()
        follow.wait()


def main(args):
    if not args or len(args) > 3 or (len(args) == 3 and args[1] != "chat"):
        raise ValueError(USAGE)
    stage = args[0].removesuffix(".nix").rstrip("/")
    mode = args[1] if len(args) > 1 else "review"
    if mode not in ("review", "go", "chat") or not all(
            re.fullmatch(r"[a-zA-Z0-9_+-][a-zA-Z0-9_.+-]*", part) for part in stage.split("/")):
        raise ValueError(USAGE)
    name = stage.replace("/", "-")
    # Keep small pointers separate from *.json plans consumed by work.py.
    state = STORE / ".run" / stage
    reviewed, launched = state / "review", state / "launched"
    pointer = launched if mode == "chat" else reviewed
    preview = mode == "review" or (mode == "go" and not reviewed.exists())
    if preview:
        raw = evaluate(stage, name)
        digest = hashlib.sha256(raw).hexdigest()
        plan_id = json.loads(raw)["id"]
    else:
        if not pointer.exists():
            raise ValueError("no submitted plan for this stage")
        plan_id, digest = pointer.read_text().split()
    if not re.fullmatch("[0-9a-f]{16}", plan_id):
        raise ValueError("invalid plan ID")
    path = STORE / f"{name}-{plan_id}.json"
    if not preview:
        raw = path.read_bytes()
    plan = json.loads(raw)
    if plan["name"] != name or plan["id"] != plan_id or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("reviewed plan changed; refusing")
    ref = f"{plan_id} {digest}\n".encode()
    if preview:
        save(path, raw, immutable=True)
    if mode != "chat":
        review(plan, path, digest)
    if preview:
        save(reviewed, ref)
    count = len(list(rooms(plan)))
    if mode == "go":
        if preview and count:
            print(f"Review saved. Submit with: system/hosts/mac/run.sh {stage} go")
            return
        # Never reopen the file between digest check, display and submission.
        sp.run(lab("run"), input=raw, check=True)
        save(launched, ref)
        if not count:
            return
        print(f"Reattach: system/hosts/mac/run.sh {stage} chat" + (" ROOM_NUMBER" if count > 1 else ""))
        if count != 1 or not sys.stdin.isatty():
            return
    if mode in ("chat", "go"):
        number = int(args[2]) if len(args) == 3 else 1
        chat(plan, number, state / f"{digest}-{number}.attempt")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except KeyboardInterrupt:
        pass  # Detach only.
    except (ValueError, OSError, sp.CalledProcessError) as err:
        sys.exit(str(err))
