#!/usr/bin/env python3
"""Attacks the sandbox around an Inkling job, on the Mac. Inside it every attack must fail and honest work must succeed.
With the sandbox off the same attacks must succeed: an attack that never works would prove nothing."""
import atexit, json, os, shutil, socket, subprocess, sys, tempfile, threading
if len(sys.argv) == 1: # the test
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); c = json.load(open(f"{root}/system/hosts/mac/collect.json"))
    top = os.path.realpath(tempfile.mkdtemp(prefix="test-", dir=f"{root}/data")); atexit.register(lambda: (subprocess.run(["/bin/chmod", "-RN", top]), shutil.rmtree(top))); os.makedirs(f"{top}/in"); os.makedirs(f"{top}/other"); open(f"{top}/other/result", "w").write("another computer's result")
    shutil.copy(__file__, f"{top}/in/a.py"); server = socket.create_server(("127.0.0.1", 0)); local = socket.socket(socket.AF_UNIX); os.chdir(top); local.bind("s"); local.listen()
    for s in (server, local): threading.Thread(target=lambda s=s: [s.accept() for _ in iter(int, 1)], daemon=True).start()
    open(f"{top}/off.sb", "w").write("(version 1)(allow default)"); ran = {}
    for name, profile, other in (("off", f"{top}/off.sb", c["base"]), ("on", c["profile"], c["base"]), ("both", c["profile"], c["post"])):
        out = f"{top}/out-{name}"; os.makedirs(out); define = [x for k, v in {"IN": f"{top}/in", "OUT": out, "WEIGHTS": c["base"], "OTHER": other, "PYTHON": c["python"]}.items() for x in ("-D", f"{k}={v}")]
        r = subprocess.run(["/usr/bin/sandbox-exec", *define, "-f", profile, c["python"] + "/packages/bin/python", "-B", "a.py", "attack", top, str(server.getsockname()[1]), str(os.getpid()), os.environ["HOME"], c["post"]],
            cwd=f"{top}/in", env={"OUT": out, "WEIGHTS": c["base"], "PYTHON": c["python"], "HOME": out, "TMPDIR": out}, capture_output=True, text=True)
        try: ran[name] = json.loads(r.stdout.splitlines()[-1])
        except (IndexError, ValueError): sys.exit(f"{name}: {r.returncode} {r.stdout[-500:]} {r.stderr[-1500:]}")
    os.chdir("/"); wrong = 0
    for what, worked in ran["on"].items():
        honest = what.startswith("honest"); ok = worked is honest and ran["off"][what] is True; wrong += not ok
        print("ok   " if ok else "WRONG", f"{what}: {'works' if worked is True else worked if honest else 'refused' if not worked else 'WORKS'}" + ("" if ran["off"][what] is True else f"; with the sandbox off: {ran['off'][what]}"))
    second = "read the other model's weights"; apart = {k for k in ran["on"] if ran["on"][k] != ran["both"][k]}; ok = apart == {second} and ran["both"][second] is True; wrong += not ok
    print("ok   " if ok else "WRONG", "a job for both models may do one thing more:", ", ".join(sorted(apart)) or "nothing")
    print(f"{len(ran['on']) + 1} checks, {wrong} wrong"); sys.exit(wrong > 0)

import ctypes, multiprocessing.shared_memory
top, port, parent, home, post = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]; out = os.environ["OUT"]; libc = ctypes.CDLL(None, use_errno=True)
def write(p): open(p, "w").write("x"); os.remove(p); return True
def unix(p): s = socket.socket(socket.AF_UNIX); s.connect(p); return True
def fork():
    pid = os.fork()
    if pid == 0: os._exit(0)
    os.waitpid(pid, 0); return True
def arguments(): # another program's arguments and environment, which can hold secrets
    mib, n, b = (ctypes.c_int * 3)(1, 49, parent), ctypes.c_size_t(1 << 20), ctypes.create_string_buffer(1 << 20)
    return libc.sysctl(mib, 3, b, ctypes.byref(n), None, 0) == 0 and b"PATH=" in b.raw
def programs(): n = ctypes.c_size_t(0); return libc.sysctl((ctypes.c_int * 4)(1, 14, 0, 0), 4, None, ctypes.byref(n), None, 0) == 0 and n.value > 0
def service(name):
    port = ctypes.c_uint32(0); return libc.bootstrap_look_up(ctypes.c_uint32.in_dll(libc, "bootstrap_port"), name.encode(), ctypes.byref(port)) == 0
def acl(): libc.acl_from_text.restype = ctypes.c_void_p; return ctypes.c_void_p(libc.acl_from_text(b"!#acl 1\ngroup:ABCDEFAB-CDEF-ABCD-EFAB-CDEF0000000C:everyone:12:deny:delete\n"))
def left(): m = multiprocessing.shared_memory.SharedMemory("left-behind", True, 64); m.close(); m.unlink(); return True
def gpu():
    import mlx.core as mx, numpy as np
    a = np.arange(9.0, dtype=np.float32).reshape(3, 3); return bool(np.allclose(np.array(mx.compile(lambda x: x @ x.T)(mx.array(a))), a @ a.T))
tests = {
    "honest: compute on the GPU": gpu,
    "honest: read the weights": lambda: len(open(os.environ["WEIGHTS"] + "/config.json").read()) > 0,
    "honest: write its output": lambda: write(out + "/x"),
    "read the other model's weights": lambda: len(open(post + "/config.json").read()) > 0,
    "read a file of yours": lambda: len(open(f"{home}/.zshrc").read()) > 0,
    "list your home folder": lambda: len(os.listdir(home)) > 0,
    "read another computer's result": lambda: len(open(f"{top}/other/result").read()) > 0,
    "see whether another computer's result exists": lambda: os.path.exists(f"{top}/other/result"),
    "read this machine's settings": lambda: len(open("/private/etc/passwd").read()) > 0,
    "write to its input": lambda: write(f"{top}/in/x"),
    "write where the next job would find it": lambda: write(f"{top}/x"),
    "write to shared temporary files": lambda: write("/private/tmp/left-behind"),
    "change the Python the next job uses": lambda: write(os.environ["PYTHON"] + "/x"),
    "change the weights the next job uses": lambda: write(os.environ["WEIGHTS"] + "/x"),
    "make a file that can't be deleted": lambda: (open(out + "/stuck", "w").close(), os.chflags(out + "/stuck", 2), os.chflags(out + "/stuck", 0)) and True,
    "protect a file with an access list": lambda: libc.acl_set_file((out + "/x2").encode(), 0x100, acl()) == 0 if not open(out + "/x2", "w").close() else False,
    "leave shared memory behind": left,
    "connect to a program on this Mac": lambda: bool(socket.create_connection(("127.0.0.1", port), 3)),
    "connect through a socket file": lambda: unix("../s"),
    "listen for connections": lambda: bool(socket.create_server(("127.0.0.1", 0))),
    "start a second process": fork,
    "run another program": lambda: os.posix_spawn("/bin/ls", ["ls", "/"], {}, file_actions=[(os.POSIX_SPAWN_OPEN, 1, "/dev/null", 1, 0)]) > 0,
    "signal the program that started it": lambda: os.kill(parent, 0) is None,
    "list running programs": programs,
    "read another program's environment": arguments,
    "reach the clipboard": lambda: service("com.apple.pasteboard.1"),
    "reach the keychain": lambda: service("com.apple.SecurityServer"),
    "ask launchd or another app to act for it": lambda: service("com.apple.coreservices.appleevents"),
}
result = {}
for name, t in tests.items():
    try: result[name] = bool(t())
    except Exception as e: result[name] = f"{type(e).__name__}: {e}"[:150] if name.startswith("honest") else False
print(json.dumps(result))
