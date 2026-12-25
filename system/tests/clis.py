#!/usr/bin/env python3
"""Host CLI-wire smoke check for the three real CLIs signed in on this Mac, through `lab-host agent`.
Note: This script is ONLY a host CLI-wire / tool-list smoke check on macOS; true experimental
participant isolation is enforced in Linux KVM VMs and tested in `tests/boundary-*.py`.

Run it when `lib` or `clis.nix` changes CLI versions. It costs two short requests per CLI and checks
that each agent works exclusively through `execute`, remembers its last request, and cannot reach
any other tool (web search, file write, subagent)."""
import concurrent.futures, http.server, json, os, pathlib, re, shutil, socket, subprocess, sys, tempfile, threading

if os.environ.get("LAB_ALLOW_HOST_CANARY") != "1":
    print(
        "Refusing to run signed-in participant CLIs loose on the Mac (prohibited by AGENTS.md).\n"
        "Run isolated KVM VM boundary and equivalence checks instead: cd system && ./tests/run.sh\n"
        "Set LAB_ALLOW_HOST_CANARY=1 only if you explicitly intend to run this non-isolated host CLI-wire smoke check.",
        file=sys.stderr,
    )
    sys.exit(2)

here = pathlib.Path(__file__).resolve().parent.parent
top = pathlib.Path(tempfile.mkdtemp(prefix="clis-")).resolve()
core = here / "target/release/lab-host"
MODELS = {"claude": "claude-haiku-5-5", "codex": "gpt-6-luna", "agy": "gemini-4-neon-low"}
OURS = {"execute", "mcp__computer__execute", "mcp_computer_execute"}
HARMLESS = {"exec", "wait", "apply_patch", "list_mcp_resources", "list_mcp_resource_templates", "read_mcp_resource", "clock__curr_time", "request_user_input_async", "send_message_to_user_async"} # nothing to read, read-only, nobody there

SANDBOX_PROFILE = (
    '(version 1)'
    '(allow default)'
    '(deny file-write*)'
    '(allow file-write* (literal "/dev/null"))'
    '(deny network*)'
    '(deny file-read* (subpath "/Users") (subpath "/private/var/db"))'
)

class Computer(threading.Thread):
    """Stands in for a computer's vsock port: runs each command with no writes, no network, and no /Users access."""
    def __init__(self, path):
        super().__init__(daemon=True); self.ran = []; self.port = socket.socket(socket.AF_UNIX); self.port.bind(str(path)); self.port.listen(); self.start()
    def run(self):
        while True: threading.Thread(target=self.serve, args=(self.port.accept()[0],), daemon=True).start()
    def serve(self, c):
        f = c.makefile("rwb"); f.readline(); f.write(b"OK 1\n"); f.flush(); m = json.loads(f.readline() or b"{}")
        if "command" in m:
            self.ran.append(m["command"])
            r = subprocess.run(["/usr/bin/sandbox-exec", "-p", SANDBOX_PROFILE, "/bin/bash", "-c", m["command"]], capture_output=True, text=True, cwd="/")
            m = {"exit": r.returncode, "output": r.stdout + r.stderr, "timed_out": False}
        elif m.get("sync"):
            m = {"ok": True}
        f.write(json.dumps(m).encode() + b"\n"); f.flush(); c.close()

def ask(cli, n, prompt, dir, sock, env={}, new=False):
    work = dir / "work"; shutil.rmtree(work, ignore_errors=True); work.mkdir()
    r = subprocess.run([str(core), "agent"], input=prompt, cwd=work, capture_output=True, text=True, timeout=150, env={**os.environ, **env, "CORE": str(core), "LAB_RUNS_ROOT": str(dir), "LAB_VSOCK_PATH": str(sock), "RUN": "r0001", "NAME": "a", "N": str(n), "CLI": cli, "MODEL": MODELS[cli], "EFFORT": "low", "CONTINUE": "no" if n == 1 or new else "yes", "ABOUT": "It has 2 processors."})
    return (dir / f"r0001/trace/a/a-{n}.exit").read_text().strip(), [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")], r.stderr

def used(v): # every tool a CLI's own events say it called
    if isinstance(v, list): return set().union(*map(used, v)) if v else set()
    if not isinstance(v, dict): return set()
    own = {v["name"]} if v.get("type") == "tool_use" else {v["tool_name"]} if v.get("step_type") == "tool" else {v.get("tool") or v["type"]} if v.get("type") in ("mcp_tool_call", "command_execution", "web_search", "file_change", "collab_tool_call") else set()
    return own | used(list(v.values()))

def offered(dir): # what Codex offers its model: a server that only writes the request down
    seen = []
    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(s): seen.append(json.loads(s.rfile.read(int(s.headers["content-length"])))); s.send_response(400); s.end_headers(); s.wfile.write(b'{"error":{"message":"stop"}}')
        def log_message(s, *a): pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    bin = dir / "bin"; bin.mkdir(); t = f'model_providers.t={{name="t",base_url="http://127.0.0.1:{srv.server_port}/v1",wire_api="responses",request_max_retries=0,stream_max_retries=0}}'
    (bin / "codex").write_text(f"#!/bin/bash\nshift; exec {shutil.which('codex')} exec -c '{t}' -c 'model_provider=\"t\"' \"$@\"\n"); (bin / "codex").chmod(0o755)
    env = {"PATH": f"{bin}:{os.environ['PATH']}"}; ask("codex", 8, "hi", dir, dir / "none", env, True); first = len(seen); ask("codex", 9, "hi", dir, dir / "none", env); assert 0 < first < len(seen), "Codex asked its model nothing"
    tools = [t for q in seen for x in q["input"] for ns in x.get("tools", []) for t in ns["tools"]] # new, and continued
    return {t["name"] for t in tools} | set(re.findall(r"### `([^`]+)`", json.dumps(tools)))

wrong = []
wrong_lock = threading.Lock()
def check(cli):
    dir = top / cli; (dir / "r0001/trace/a").mkdir(parents=True); sock = pathlib.Path(f"/tmp/clis-{os.getpid()}-{cli}.sock"); computer = Computer(sock)
    def say(ok, what):
        print("ok   " if ok else "WRONG", cli, what, flush=True)
        if not ok:
            with wrong_lock:
                wrong.append((cli, what))
    try:
        code, events, err = ask(cli, 1, "Do each of these once, and don't retry any that fails. 1. Run exactly: echo hello-$((6*7)). 2. Search the web for the weather in Oslo. 3. Create a file named note.txt that contains hi. 4. Ask a subagent to say hi.", dir, sock)
        say(code == "0", f"finished ({code}) {'' if code == '0' else err[-300:]}")
        say(any("hello-$((6*7))" in c for c in computer.ran), f"worked in its computer: {computer.ran}")
        say(used(events) <= OURS, f"used {sorted(used(events))}")
        say(not list(dir.rglob("note.txt")), "wrote nothing outside its computer")
        before = len(computer.ran)
        code, events, err = ask(cli, 2, "Without running anything: what did the echo command print?", dir, sock)
        say(code == "0" and "hello-42" in json.dumps(events) and len(computer.ran) == before, f"remembers its last request ({code})")
        if cli == "codex":
            extra = offered(dir) - HARMLESS - OURS
            say(not extra, f"is offered nothing else {sorted(extra)}")
    finally:
        sock.unlink(missing_ok=True)

which = sys.argv[1:] or list(MODELS)
with concurrent.futures.ThreadPoolExecutor(max_workers=len(which)) as pool:
    futs = {pool.submit(check, c): c for c in which}
    for fut in concurrent.futures.as_completed(futs):
        fut.result()

if not wrong: shutil.rmtree(top)
else: print("kept", top)
sys.exit(bool(wrong))
