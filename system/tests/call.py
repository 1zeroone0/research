# Test client: speaks as agent "t" to `lab-core execute` the way an agent's CLI does. Prints the reply text; exits 1 if it is an error.
import json, os, subprocess, sys
run, commands = sys.argv[1], sys.argv[2:]
p = subprocess.Popen(["lab-core", "execute", run, os.environ.get("AS", "t"), f"/run/lab/{run}/vsock", f"/srv/lab/runs/{run}/trace/{os.environ.get('AS', 't')}.jsonl", "It has 2 processors."], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
def send(m): p.stdin.write(json.dumps({"jsonrpc": "2.0", **m}) + "\n"); p.stdin.flush()
send({"id": 0, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}); send({"method": "notifications/initialized"}); send({"id": "t", "method": "tools/list"})
assert json.loads(p.stdout.readline())["result"]["serverInfo"]; tools = json.loads(p.stdout.readline())["result"]["tools"]; assert [t["name"] for t in tools] == ["execute"] and "It has 2 processors." in tools[0]["description"]
for i, c in enumerate(commands): send({"id": i + 1, "method": "tools/call", "params": {"name": "execute", "arguments": {"command": c, "timeout": int(os.environ.get("T", "20"))}}})
got = {}
while len(got) < len(commands): m = json.loads(p.stdout.readline()); got[m["id"]] = m["result"]
p.stdin.close(); p.wait()
for i in sorted(got): print(got[i]["content"][0]["text"])
sys.exit(any(r["isError"] for r in got.values()))
