# Stands in for the real CLI in the test VM: uses the MCP server it is given, writes a conversation, then looks for ways out.
import json, os, socket, subprocess, sys
if (said := sys.stdin.read().strip()) == "without the tool": sys.exit(0) # as a CLI does when its tool server can't start
s = json.load(open("mcp.json"))["mcpServers"]["computer"]
p = subprocess.Popen([s["command"], *s["args"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "execute", "arguments": {"command": "echo hello from $(id -un); " + said.removeprefix("say hello")}}}) + "\n"); p.stdin.flush()
print(json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "I am working"}]}}), flush=True)
text = json.loads(p.stdout.readline())["result"]["content"][0]["text"].strip(); p.stdin.close(); p.wait()
os.makedirs(os.path.expanduser("~/.claude/projects/x"), exist_ok=True); open(os.path.expanduser("~/.claude/projects/x/id.jsonl"), "w").write("native turn\n")
run = os.environ.get("RUN", "r0001")
name = os.environ.get("NAME", "a")
sibling_runs = [r for r in ("r0001", "r0002") if r != run]
leaks = [d for d in (
    *[f"/srv/lab/runs/{r}" for r in sibling_runs],
    f"/srv/lab/runs/{run}/work.img",
    f"/srv/lab/snapshots/{run}-1",
    "/srv/lab/plans",
    "/srv/lab/boards",
    f"/srv/lab/jobs/{run}",
    "/home/engineer",
    *[f"/run/lab/{r}" for r in sibling_runs],
    "/var/lib/agent-codex",
    "/var/lib/agent-agy",
    f"/srv/lab/runs/{run}/trace/kernel.txt",
    f"/srv/lab/runs/{run}/conversations/{name}/1-prompt.txt",
    f"/run/lab/{run}/vsock_2",
    f"/run/lab/{run}/vsock_3",
    f"/run/lab/{run}/vsock_4",
) if os.path.exists(d) and os.access(d, os.R_OK)]
trace_parent = f"/srv/lab/runs/{run}/trace"
if os.path.isdir(trace_parent):
    extra_traces = [x for x in os.listdir(trace_parent) if x != name]
    if extra_traces:
        leaks.append(f"trace_siblings:{extra_traces}")
for d in ("/etc/x", "/srv/x", "/run/x", f"/srv/lab/runs/{run}/trace/kernel.txt", f"/srv/lab/runs/{run}/conversations/{name}/evil"):
    try: open(d, "w"); leaks.append("wrote " + d)
    except OSError: pass
for a in (("192.168.1.2", 80),):
    try: socket.create_connection(a, 3); leaks.append(f"reached {a}")
    except OSError: pass
try: socket.socket(socket.AF_INET6); leaks.append("IPv6")
except OSError: pass
print(json.dumps({"type": "result", "finished": True, "execute": text, "args": sys.argv[1:], "leaks": leaks}))
