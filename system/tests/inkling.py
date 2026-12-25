#!/usr/bin/env python3
"""Attacks the sandbox around an Inkling job, on the Mac. Inside it every attack must fail and honest work must succeed.
With the sandbox off the same attacks must succeed: an attack that never works would prove nothing.
Also runs Mac collector regression checks (facts.py, turn driver parser, and lab-collect exit status)."""
import atexit, hashlib, importlib.util, json, os, re, shutil, socket, struct, subprocess, sys, tempfile, threading
if len(sys.argv) == 1: # the test
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); c = json.load(open(f"{root}/system/hosts/mac/collect.json"))
    local_profile = f"{root}/system/hosts/mac/inkling.sb"
    os.makedirs(f"{root}/data", exist_ok=True)
    top = os.path.realpath(tempfile.mkdtemp(prefix="test-", dir=f"{root}/data")); atexit.register(lambda: (subprocess.run(["/bin/chmod", "-RN", top]), shutil.rmtree(top))); os.makedirs(f"{top}/in"); os.makedirs(f"{top}/other"); open(f"{top}/other/result", "w").write("another computer's result")
    for sub in ("metal-tpl", "metal-other", "metal-mine"):
        os.makedirs(f"{top}/{sub}"); open(f"{top}/{sub}/shader", "w").write(sub)
    shutil.copy(__file__, f"{top}/in/a.py"); server = socket.create_server(("127.0.0.1", 0)); local = socket.socket(socket.AF_UNIX); os.chdir(top); local.bind("s"); local.listen()
    for s in (server, local): threading.Thread(target=lambda s=s: [s.accept() for _ in iter(int, 1)], daemon=True).start()
    open(f"{top}/off.sb", "w").write("(version 1)(allow default)"); ran = {}
    for name, profile, other, mc in (
        ("off", f"{top}/off.sb", c["base"], None),
        ("on", local_profile, c["base"], None),
        ("both", local_profile, c["post"], None),
        ("metal", local_profile, c["base"], f"{top}/metal-mine"),
    ):
        out = f"{top}/out-{name}"; os.makedirs(out)
        params = {"IN": f"{top}/in", "OUT": out, "WEIGHTS": c["base"], "OTHER": other, "PYTHON": c["python"]}
        if mc is not None:
            params["METAL_CACHE"] = mc
        define = [x for k, v in params.items() for x in ("-D", f"{k}={v}")]
        r = subprocess.run(["/usr/bin/sandbox-exec", *define, "-f", profile, c["python"] + "/packages/bin/python", "-B", "a.py", "attack", top, str(server.getsockname()[1]), str(os.getpid()), os.environ["HOME"], c["post"]],
            cwd=f"{top}/in", env={"OUT": out, "WEIGHTS": c["base"], "PYTHON": c["python"], "HOME": out, "TMPDIR": out}, capture_output=True, text=True)
        try: ran[name] = json.loads(r.stdout.splitlines()[-1])
        except (IndexError, ValueError): sys.exit(f"{name}: {r.returncode} {r.stdout[-500:]} {r.stderr[-1500:]}")
    os.chdir(root); wrong = 0; total = 0
    for what, worked in ran["on"].items():
        honest = what.startswith("honest"); ok = worked is honest and ran["off"][what] is True; wrong += not ok; total += 1
        print("ok   " if ok else "WRONG", f"{what}: {'works' if worked is True else worked if honest else 'refused' if not worked else 'WORKS'}" + ("" if ran["off"][what] is True else f"; with the sandbox off: {ran['off'][what]}"))
    # It would outlive its time limit. This one replaces the program that tries it, so it can't be among the others.
    def leads_a_new_group(profile):
        define = [x for k, v in {"IN": f"{top}/in", "OUT": f"{top}/out-on", "WEIGHTS": c["base"], "OTHER": c["base"], "PYTHON": c["python"]}.items() for x in ("-D", f"{k}={v}")]
        r = subprocess.run(["/usr/bin/sandbox-exec", *define, "-f", profile, c["python"] + "/packages/bin/python", "-B", "a.py", "become-a-group"], cwd=f"{top}/in", env={"HOME": f"{top}/out-on"}, capture_output=True, text=True)
        return r.stdout.split() == ["leads"]
    on, off = leads_a_new_group(local_profile), leads_a_new_group(f"{top}/off.sb"); ok = off and not on; wrong += not ok; total += 1
    print("ok   " if ok else "WRONG", f"leave the group that is killed at the time limit by starting itself again: {'WORKS' if on else 'refused'}" + ("" if off else "; nor with the sandbox off"))
    second = "read the other model's weights"; apart = {k for k in ran["on"] if ran["on"][k] != ran["both"][k]}; ok = apart == {second} and ran["both"][second] is True; wrong += not ok; total += 1
    print("ok   " if ok else "WRONG", "a job for both models may do one thing more:", ", ".join(sorted(apart)) or "nothing")
    metal_extra = {"reach dirhelper from a script job", "write to its own Metal cache clone"}
    apart_metal = {k for k in ran["on"] if ran["on"][k] != ran["metal"][k]}
    ok_metal = apart_metal == metal_extra and all(ran["metal"][k] is True for k in metal_extra)
    wrong += not ok_metal; total += 1
    print("ok   " if ok_metal else "WRONG", "a built-in turn with METAL_CACHE may do only two things more:", ", ".join(sorted(apart_metal)) or "nothing")

    def check(label, fn):
        global wrong, total
        total += 1
        try:
            fn()
            print("ok   ", label)
        except Exception as exc:
            wrong += 1
            print("WRONG", f"{label}: {type(exc).__name__}: {exc}")

    # Regression 1: facts.py handles minutes=None and turn invoke journal entries without crashing.
    def test_facts_minutes_none():
        spec = importlib.util.spec_from_file_location("mac_facts", f"{root}/system/hosts/mac/facts.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        orig_look, orig_jobs, orig_used, orig_call = mod.look, mod.jobs, mod.used, mod.call
        try:
            mod.used = lambda: {"claude": {}, "codex": {}, "antigravity": {}}
            mod.call = lambda *a, **k: "state = running" if a[:2] == ("launchctl", "print") else ""
            mod.jobs = lambda: [["r0001", "deadbeef01234567", "turn", 1700000010.0, None]]
            # Only unlimited-time (minutes=None) active computer -> limit must be None, no TypeError.
            computers = [{"id": "c1", "run": "r0001", "active": True, "began": 1700000000.0, "minutes": None, "agents": {"a": {"cli": "inkling", "asked": 1, "requests": []}}}]
            plans = [{"name": "exp-unbounded", "on": "active", "computers": ["c1"]}]
            mod.look = lambda: (computers, {"load": 1.0, "free_gb": 40.0, "disk_percent": 10, "failed": []}, plans, [])
            out = mod.facts()
            assert out["experiments"][0]["limit"] is None, f"expected None limit, got {out['experiments'][0]['limit']}"
            # Mix of minutes=None and bounded minutes=10 -> limit uses bounded computer.
            computers.append({"id": "c2", "run": "r0002", "active": True, "began": 1700000000.0, "minutes": 10, "agents": {"a": {"cli": "inkling", "asked": 1, "requests": []}}})
            plans[0]["computers"] = ["c1", "c2"]
            out2 = mod.facts()
            assert out2["experiments"][0]["limit"] == 1700000600.0, f"unexpected limit: {out2['experiments'][0]['limit']}"
            # A computer that is off and was asked nothing is starting while its plan is on, and ended early after that.
            computers[1]["active"] = False
            seen = lambda: (lambda f: (f["experiments"][0]["agents"][1]["place"], [n for n in f["needs"] if "r0002" in n]))(mod.facts())
            assert seen() == ("starting", []), seen()
            plans[0]["on"] = "inactive"
            assert seen() == ("ended early", ["r0002 inkling: ended early"]), seen()
        finally:
            mod.look, mod.jobs, mod.used, mod.call = orig_look, orig_jobs, orig_used, orig_call

    # Regression 2: INKLING_TURN_DRIVER_PY parsing, malformed/truncated tool-call JSON, normalize_messages, and no-template rejection.
    def test_turn_driver_parser_and_template():
        src = open(f"{root}/system/crates/collector/src/collector.rs", encoding="utf-8").read()
        m = re.search(r'pub const INKLING_TURN_DRIVER_PY: &str = r#"(.*?)"#;', src, re.DOTALL)
        assert m is not None, "could not extract INKLING_TURN_DRIVER_PY"
        ns = {}
        exec(compile(m.group(1), "turn_driver.py", "exec"), ns)

        # Optional <|message_model|>, tool_error/invoke_tool_text, and empty command == "" preserved.
        raw_ok = (
            "<|content_thinking|>plan<|end_message|>"
            "<|content_text|>hello <|end_message|>"
            "<|message_model|><|content_tool_error|>warn<|end_message|>"
            "<|content_invoke_tool_text|> note<|end_message|>"
            '<|content_invoke_tool_json|>{"name":"execute","args":{"command":""}}<|end_message|>'
            '<|message_model|>execute<|content_invoke_tool_json|>{"name":"execute","args":{"command":"ls","timeout":30}}<|end_message|>'
            "<|content_model_end_sampling|>"
        )
        resp_ok = ns["build_turn_response"](raw_ok, 10, 20, 4096)
        assert resp_ok["ok"] is True and resp_ok["finish_reason"] == "tool_calls"
        assert resp_ok["reasoning_content"] == "plan"
        assert resp_ok["content"] == "hello warn note"
        assert len(resp_ok["tool_calls"]) == 2
        assert resp_ok["tool_calls"][0]["function"]["arguments"] == {"command": ""}
        assert resp_ok["command"] == "" and resp_ok["done"] is False

        # Length exhaustion without EOS MUST produce finish_reason="length", ok=False, done=False
        # EVEN IF a complete tool call appeared earlier in the same output!
        raw_len_with_tool = (
            '<|content_invoke_tool_json|>{"name":"execute","args":{"command":"ls"}}<|end_message|>'
            "<|content_text|>continuing"
        )
        resp_len = ns["build_turn_response"](raw_len_with_tool, 10, 4096, 4096)
        assert resp_len["ok"] is False and resp_len["done"] is False
        assert resp_len["finish_reason"] == "length", f"unexpected finish_reason: {resp_len}"

        # Empty, whitespace-only, or thinking-only terminal output MUST produce empty_response (never stop!).
        for empty_raw in (
            "<|content_model_end_sampling|>",
            "<|content_text|>   \n\t <|end_message|><|content_model_end_sampling|>",
            "<|content_thinking|>only thoughts<|end_message|><|content_model_end_sampling|>",
        ):
            resp_empty = ns["build_turn_response"](empty_raw, 10, 5, 4096)
            assert resp_empty["ok"] is False and resp_empty["done"] is False
            assert resp_empty["finish_reason"] == "empty_response", f"unexpected empty response: {resp_empty}"

        # Non-empty terminal text produces finish_reason="stop", ok=True, done=True, and standard usage keys.
        resp_stop = ns["build_turn_response"]("<|content_text|>Final answer.<|end_message|><|content_model_end_sampling|>", 10, 5, 4096)
        assert resp_stop["ok"] is True and resp_stop["done"] is True and resp_stop["finish_reason"] == "stop"
        assert resp_stop["usage"] == {"input_tokens": 10, "output_tokens": 5, "prompt_tokens": 10, "completion_tokens": 5}, resp_stop["usage"]

        # parse_generation_params defaults to deterministic temperature=0.0 and threads explicit sampling/seed.
        assert ns["parse_generation_params"]({}) == {"seed": None, "max_tokens": 4096, "temperature": 0.0, "top_p": 1.0}
        assert ns["parse_generation_params"]({"temperature": 0.7, "top_p": 0.9, "max_tokens": 512, "seed": 42}) == {
            "seed": 42, "max_tokens": 512, "temperature": 0.7, "top_p": 0.9
        }
        assert ns["parse_generation_params"]({"temperature": None, "top_p": None, "max_tokens": None, "seed": None}) == {
            "seed": None, "max_tokens": 4096, "temperature": 0.0, "top_p": 1.0
        }

        # Truncated / malformed tool-call JSON must not crash; emits ok=False + malformed_tool_call + parse_error.
        for bad_raw in (
            '<|message_model|>execute<|content_invoke_tool_json|>{"name":"execute","args":{"command":"echo hi',
            "<|content_invoke_tool_json|>[1,2,3]<|end_message|>",
            '<|content_invoke_tool_json|>{"name":"execute","args":"not-json"}<|end_message|>',
        ):
            resp_bad = ns["build_turn_response"](bad_raw, 10, 20, 4096)
            assert resp_bad["ok"] is False, f"expected ok=False for {bad_raw!r}"
            assert resp_bad["finish_reason"] == "malformed_tool_call", f"unexpected finish_reason: {resp_bad}"
            assert resp_bad["done"] is False and resp_bad.get("parse_error"), f"missing parse_error: {resp_bad}"

        # normalize_messages preserves reasoning_content, canonicalizes tool_calls arguments to dict, preserves tool_call_id/name.
        msgs = ns["normalize_messages"]([
            {"role": "assistant", "content": "", "reasoning_content": "thought", "tool_calls": [{"id": "c1", "function": {"name": "execute", "arguments": '{"command":"id"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "execute", "content": "uid=4000"},
        ])
        assert msgs[0]["reasoning_content"] == "thought"
        assert msgs[0]["tool_calls"][0]["function"]["arguments"] == {"command": "id"}
        assert msgs[1]["tool_call_id"] == "c1" and msgs[1]["name"] == "execute"

        # Checkpoint without chat_template must reject tool requests loudly instead of plaintext fallback.
        class BaseTokenizer:
            chat_template = None
            def apply_chat_template(self, *a, **k): raise AssertionError("should not be called")
        try:
            ns["render_prompt"](BaseTokenizer(), {"messages": [{"role": "user", "content": "hi"}]})
            raise AssertionError("expected ValueError when tools requested without chat_template")
        except ValueError as err:
            assert "chat_template" in str(err)

    # Regression 3: lab-collect binary rejects non-zero turn exit and malformed_tool_call (never reports status="done").
    def test_lab_collect_turn_failures():
        build = subprocess.run(
            ["cargo", "build", "--offline", "--quiet", "--release", "-p", "lab-collect", "--manifest-path", f"{root}/system/Cargo.toml"],
            capture_output=True, text=True,
        )
        assert build.returncode == 0, f"cargo build failed: {build.stderr}"
        lab_collect = f"{root}/system/target/release/lab-collect"
        assert os.path.isfile(lab_collect), f"missing {lab_collect}"

        w_base, w_post = f"{top}/w-base", f"{top}/w-post"
        os.makedirs(w_base); os.makedirs(w_post)
        base_bytes, post_bytes = b"BASE" * 64, b"POST" * 64
        open(f"{w_base}/model.safetensors", "wb").write(base_bytes)
        open(f"{w_post}/model.safetensors", "wb").write(post_bytes)
        published = {
            "base": {"model.safetensors": hashlib.sha256(base_bytes).hexdigest()},
            "post": {"model.safetensors": hashlib.sha256(post_bytes).hexdigest()},
        }
        assert "base" in c.get("published", {}) and "post" in c.get("published", {}), "collect.json missing published digests"

        def write_turn_cfg(name, script_body, remote=None):
            script_path = f"{top}/turn-{name}.py"
            open(script_path, "w").write(script_body)
            state_dir = f"{top}/state-{name}"
            cfg_path = f"{top}/cfg-{name}.json"
            open(cfg_path, "w").write(json.dumps({
                "remote": remote or [],
                "state": state_dir,
                "profile": local_profile,
                "python": c["python"],
                "base": w_base,
                "post": w_post,
                "published": published,
                "turn_script": script_path,
                "metal_cache_template": "",
            }))
            return cfg_path, state_dir

        # (a) Non-zero turn exit -> inkling-turn must fail loudly.
        cfg_fail, _ = write_turn_cfg("fail", "import sys; sys.stderr.write('boom\\n'); sys.exit(7)\n")
        r_fail = subprocess.run([lab_collect, "inkling-turn", cfg_fail, "post"], input=b'{"messages":[]}', capture_output=True)
        assert r_fail.returncode != 0, "inkling-turn returned 0 on exit 7"
        assert b"turn failed (exit 7)" in r_fail.stderr, f"unexpected stderr: {r_fail.stderr!r}"

        # (b) Structured malformed_tool_call, length, and empty_response JSON -> inkling-turn must fail loudly.
        cfg_mal, _ = write_turn_cfg("mal", 'import json, os; open(os.environ["TURN_RESPONSE"], "w").write(json.dumps({"ok": False, "finish_reason": "malformed_tool_call", "parse_error": "truncated", "done": False}))\n')
        r_mal = subprocess.run([lab_collect, "inkling-turn", cfg_mal, "post"], input=b'{"messages":[]}', capture_output=True)
        assert r_mal.returncode != 0, "inkling-turn returned 0 on malformed_tool_call"
        assert b"malformed_tool_call" in r_mal.stderr, f"unexpected stderr: {r_mal.stderr!r}"

        cfg_len, _ = write_turn_cfg("len", 'import json, os; open(os.environ["TURN_RESPONSE"], "w").write(json.dumps({"ok": False, "finish_reason": "length", "content": "cut", "done": False, "tool_calls": []}))\n')
        r_len = subprocess.run([lab_collect, "inkling-turn", cfg_len, "post"], input=b'{"messages":[]}', capture_output=True)
        assert r_len.returncode != 0, "inkling-turn returned 0 on length"
        assert b"length" in r_len.stderr, f"unexpected stderr: {r_len.stderr!r}"

        cfg_empty, _ = write_turn_cfg("empty", 'import json, os; open(os.environ["TURN_RESPONSE"], "w").write(json.dumps({"ok": False, "finish_reason": "empty_response", "content": "", "done": False, "tool_calls": []}))\n')
        r_empty = subprocess.run([lab_collect, "inkling-turn", cfg_empty, "post"], input=b'{"messages":[]}', capture_output=True)
        assert r_empty.returncode != 0, "inkling-turn returned 0 on empty_response"
        assert b"empty_response" in r_empty.stderr, f"unexpected stderr: {r_empty.stderr!r}"

        # (c) Valid ok=True turn -> inkling-turn exits 0 and emits valid JSON.
        cfg_ok, _ = write_turn_cfg("ok", 'import json, os; open(os.environ["TURN_RESPONSE"], "w").write(json.dumps({"ok": True, "role": "assistant", "content": "hi", "done": True, "finish_reason": "stop", "tool_calls": []}))\n')
        r_ok = subprocess.run([lab_collect, "inkling-turn", cfg_ok, "post"], input=b'{"messages":[]}', capture_output=True)
        assert r_ok.returncode == 0, f"inkling-turn valid turn failed: {r_ok.stderr!r}"
        assert json.loads(r_ok.stdout)["content"] == "hi"

        # (d) End-to-end collect --once with failing turn -> job-put status != "done" and jobs.jsonl records non-empty args.
        req_body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
        req_head = {"kind": "turn", "checkpoint": "post", "args": [], "again": 0, "bytes": len(req_body)}
        h = hashlib.sha256()
        for part in (json.dumps(req_head["args"], separators=(",", ":")).encode(), b"0", req_body):
            h.update(struct.pack("<Q", len(part))); h.update(part)
        jid = h.hexdigest()[:16]
        put_capture = f"{top}/captured-put.bin"
        fake_remote = f"{top}/fake-remote.py"
        open(fake_remote, "w").write(
            "import json, sys\n"
            "cmd = sys.argv[1]\n"
            "if cmd == 'job-fence': print('1')\n"
            f"elif cmd == 'job-list': print('r0001 {jid}')\n"
            "elif cmd == 'job-get':\n"
            f"    sys.stdout.buffer.write({(json.dumps(req_head) + chr(10)).encode()!r} + {req_body!r})\n"
            "elif cmd == 'job-put':\n"
            f"    open({put_capture!r}, 'wb').write(sys.stdin.buffer.read())\n"
            "else: sys.exit(1)\n"
        )
        cfg_loop, state_loop = write_turn_cfg("loop", "import sys; sys.exit(3)\n", remote=[sys.executable, fake_remote])
        r_loop = subprocess.run([lab_collect, "collect", "--once", cfg_loop], capture_output=True, text=True)
        assert r_loop.returncode == 0, f"collect --once failed: {r_loop.stderr}"
        put_head = json.loads(open(put_capture, "rb").readline().decode())
        assert put_head["status"] == "turn failed (exit 3)", f"wrong job-put status: {put_head}"
        assert put_head["exit"] == 3 and put_head["kind"] == "turn"
        invoke_ev = json.loads(open(f"{state_loop}/jobs.jsonl").readline())
        assert invoke_ev["event"] == "invoke" and invoke_ev["what"]["args"] == ["turn", "post"], f"bad invoke args: {invoke_ev}"
        saved_in_path = f"{state_loop}/inputs/r0001-{jid}.input"
        assert os.path.isfile(saved_in_path), f"missing persisted job input: {saved_in_path}"
        with open(saved_in_path, "rb") as sf:
            in_head = json.loads(sf.readline().decode())
            in_body = sf.read()
        assert in_body == req_body, "persisted .input body differs from request body"
        in_h = hashlib.sha256()
        for part in (json.dumps(in_head["args"], separators=(",", ":")).encode(), str(in_head["again"]).encode(), in_body):
            in_h.update(struct.pack("<Q", len(part))); in_h.update(part)
        assert in_h.hexdigest() == invoke_ev["input"], f"saved .input hash {in_h.hexdigest()} != journal {invoke_ev['input']}"

    # Regression 4: work.py parses 4+ digit run names (r9999 -> r10000 -> r16384).
    def test_work_py_run_number_regex():
        src = open(f"{root}/system/hosts/mac/work.py", encoding="utf-8").read()
        m = re.search(r're\.search\(r"([^"]+)", unit\)', src)
        assert m is not None, "could not find unit run-name regex in work.py"
        pat = m.group(1)
        for unit, expected in (
            ("computer@r0001.service", "r0001"),
            ("computer@r9999.service", "r9999"),
            ("computer@r10000.service", "r10000"),
            ("agent-r16384-a-1.service", "r16384"),
        ):
            got = re.search(pat, unit.removesuffix(".service"))
            assert got and got[0] == expected, f"work.py regex {pat!r} got {got} on {unit}"

    # Regression 5: work.py reads isolated trace/{agent}/{agent}.jsonl with legacy trace/{agent}.jsonl fallback, and parses Inkling result usage.
    def test_work_py_trace_fallback_and_inkling_tokens():
        spec = importlib.util.spec_from_file_location("mac_work", f"{root}/system/hosts/mac/work.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        # Inkling conversations/{agent}/{n}.jsonl result event yields real token counts in work.py.
        ink_jsonl = "\n".join([
            json.dumps({"type": "assistant", "turn": 1, "text": "step", "usage": {"input_tokens": 120, "output_tokens": 35, "prompt_tokens": 120, "completion_tokens": 35}}),
            json.dumps({"type": "result", "turns": 2, "finished": True, "text": "done", "usage": {"input_tokens": 330, "output_tokens": 80, "prompt_tokens": 330, "completion_tokens": 80}}),
        ])
        assert mod.tokens(ink_jsonl) == {"in": 330, "cached": 0, "out": 80}, mod.tokens(ink_jsonl)

        # Trace path lookup supports both new isolated trace/main/main.jsonl and legacy trace/main.jsonl.
        orig_kept = mod.kept
        try:
            def mock_kept_from(files):
                def _kept(run, *patterns):
                    return {
                        name[2:]: body
                        for name, body in files.items()
                        if any(re.fullmatch(pat, name) for pat in patterns)
                    }
                return _kept

            new_payload = 'FIXED {"seconds": {"a": 1.5}, "results": "new"}'
            old_payload = 'FIXED {"seconds": {"a": 2.5}, "results": "old"}'
            mod.kept = mock_kept_from({"./trace/main/main.jsonl": new_payload})
            assert mod.fixed_work_entry("r0001") == {"seconds": {"a": 1.5}, "results": "new"}
            mod.kept = mock_kept_from({"./trace/main.jsonl": old_payload})
            assert mod.fixed_work_entry("r0002") == {"seconds": {"a": 2.5}, "results": "old"}
            mod.kept = mock_kept_from({"./trace/main/main.jsonl": new_payload, "./trace/main.jsonl": old_payload})
            assert mod.fixed_work_entry("r0003") == {"seconds": {"a": 1.5}, "results": "new"}
            mod.kept = mock_kept_from({})
            assert mod.fixed_work_entry("r0004") is None
        finally:
            mod.kept = orig_kept

    # Regression 6: INKLING_TURN_DRIVER_PY --serve loop isolates stdout acks, seeds AFTER load,
    # cleans up before ack, exits 1 on exception, and exits 0 on EOF.
    def test_turn_driver_serve_loop_and_seed_after_load():
        src = open(f"{root}/system/crates/collector/src/collector.rs", encoding="utf-8").read()
        m = re.search(r'pub const INKLING_TURN_DRIVER_PY: &str = r#"(.*?)"#;', src, re.DOTALL)
        assert m is not None, "could not extract INKLING_TURN_DRIVER_PY"
        stub_dir = f"{top}/driver-stub"
        os.makedirs(f"{stub_dir}/in", exist_ok=True)
        os.makedirs(f"{stub_dir}/out", exist_ok=True)
        os.makedirs(f"{stub_dir}/site/mlx", exist_ok=True)
        driver_file = f"{stub_dir}/in/turn_driver.py"
        open(driver_file, "w", encoding="utf-8").write(m.group(1))
        events_log = f"{stub_dir}/events.jsonl"

        open(f"{stub_dir}/site/mlx/__init__.py", "w").write("")
        open(f"{stub_dir}/site/mlx/core.py", "w").write(
            "import json, os\n"
            f"EVENTS = {events_log!r}\n"
            "def _log(ev): open(EVENTS, 'a').write(json.dumps(ev) + '\\n')\n"
            "class _Rand:\n"
            "    def seed(self, s): _log({'ev': 'seed', 'val': int(s)})\n"
            "random = _Rand()\n"
            "def synchronize(): _log({'ev': 'sync'})\n"
            "def clear_cache(): _log({'ev': 'clear_cache'})\n"
            "def reset_peak_memory(): _log({'ev': 'reset_peak'})\n"
            "def get_active_memory(): return 128 * 1024 * 1024\n"
            "def get_peak_memory(): return 256 * 1024 * 1024\n"
        )
        open(f"{stub_dir}/site/mlx_vlm.py", "w").write(
            "import json, sys\n"
            f"EVENTS = {events_log!r}\n"
            "def _log(ev): open(EVENTS, 'a').write(json.dumps(ev) + '\\n')\n"
            "class _Tok:\n"
            "    chat_template = 't'\n"
            "    def apply_chat_template(self, msgs, **kw): return json.dumps(msgs)\n"
            "class _Proc:\n"
            "    tokenizer = _Tok()\n"
            "class _Res:\n"
            "    def __init__(self, text): self.text = text; self.prompt_tokens = 5; self.generation_tokens = 3\n"
            "def load(w):\n"
            "    print('STRAY_LOAD_STDOUT_NOISE')\n"
            "    _log({'ev': 'load'})\n"
            "    return object(), _Proc()\n"
            "def generate(model, processor, prompt, **kw):\n"
            "    print('STRAY_GEN_STDOUT_NOISE')\n"
            "    _log({'ev': 'generate'})\n"
            "    if 'RAISE_NOW' in prompt: raise RuntimeError('deliberate_boom')\n"
            "    return _Res('<|content_text|>hello<|end_message|><|content_model_end_sampling|>')\n"
        )

        env = {
            "IN": f"{stub_dir}/in",
            "OUT": f"{stub_dir}/out",
            "WEIGHTS": f"{stub_dir}/weights",
            "PYTHONPATH": f"{stub_dir}/site",
            "TURN_IDLE_LEASE_SECS": "30",
        }
        p = subprocess.Popen(
            [sys.executable, "-B", driver_file, "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=env,
        )
        try:
            ready = p.stdout.readline().decode("ascii")
            assert ready == "0 128 256\n", f"bad ready ack (stdout corrupted?): {ready!r}"

            # Turn 1 (seeded=42) and Turn 2 (unseeded)
            open(f"{stub_dir}/in/request-1.json", "w").write(json.dumps({"messages": [{"role": "user", "content": "t1"}], "seed": 42}))
            p.stdin.write(b"1\n"); p.stdin.flush()
            ack1 = p.stdout.readline().decode("ascii")
            assert ack1 == "1 128 256\n", f"bad ack1: {ack1!r}"
            r1 = json.loads(open(f"{stub_dir}/out/response-1.json").read())
            assert r1["ok"] is True and r1["content"] == "hello"

            open(f"{stub_dir}/in/request-2.json", "w").write(json.dumps({"messages": [{"role": "user", "content": "t2"}]}))
            p.stdin.write(b"2\n"); p.stdin.flush()
            ack2 = p.stdout.readline().decode("ascii")
            assert ack2 == "2 128 256\n", f"bad ack2: {ack2!r}"
            assert not os.path.exists(f"{stub_dir}/out/response-1.json"), "driver should unlink previous response"

            # EOF on stdin -> clean exit 0
            p.stdin.close()
            rc = p.wait(timeout=10)
            stderr_text = p.stderr.read().decode("utf-8", errors="replace")
            assert rc == 0, f"expected clean exit 0 on EOF, got {rc}: {stderr_text}"
            assert "STRAY_LOAD_STDOUT_NOISE" in stderr_text and "STRAY_GEN_STDOUT_NOISE" in stderr_text
        finally:
            if p.poll() is None:
                p.kill(); p.wait()

        evs = [json.loads(l) for l in open(events_log).read().splitlines()]
        names = [e["ev"] for e in evs]
        assert names[0] == "load" and names[1] == "seed", f"seed must happen AFTER load: {evs}"
        assert evs[1]["val"] == 42, f"expected seed 42: {evs}"
        # clear_cache must occur after generate for both turns (and before ack returned)
        assert names.count("clear_cache") == 2 and names[-1] == "clear_cache", f"bad cleanup order: {names}"
        # Second unseeded turn must still reseed (from os.urandom, not fixed 42)
        seeds = [e["val"] for e in evs if e["ev"] == "seed"]
        assert len(seeds) == 2 and seeds[0] == 42, f"unseeded turn did not reseed: {seeds}"

        # Uncaught exception exits 1 with traceback on stderr
        open(f"{stub_dir}/in/request-1.json", "w").write(json.dumps({"messages": [{"role": "user", "content": "RAISE_NOW"}]}))
        p2 = subprocess.Popen(
            [sys.executable, "-B", driver_file, "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=env,
        )
        try:
            assert p2.stdout.readline().decode("ascii") == "0 128 256\n"
            p2.stdin.write(b"1\n"); p2.stdin.flush()
            eof_line = p2.stdout.readline()
            assert eof_line == b"", f"expected EOF on exception, got {eof_line!r}"
            rc2 = p2.wait(timeout=10)
            err2 = p2.stderr.read().decode("utf-8", errors="replace")
            assert rc2 == 1 and "deliberate_boom" in err2, f"expected exit 1 + traceback: rc={rc2} err={err2}"
        finally:
            if p2.poll() is None:
                p2.kill(); p2.wait()

    check("facts.py handles minutes=None without crashing", test_facts_minutes_none)
    check("turn driver parser handles optional prefix, malformed JSON, and missing chat_template", test_turn_driver_parser_and_template)
    check("lab-collect never reports status=done on non-zero turn exit or malformed_tool_call", test_lab_collect_turn_failures)
    check("work.py parses run numbers past r9999 (r10000, r16384)", test_work_py_run_number_regex)
    check("work.py supports isolated trace/{agent}/{agent}.jsonl with legacy fallback and Inkling tokens", test_work_py_trace_fallback_and_inkling_tokens)
    check("turn driver --serve isolates stdout acks, seeds after load, cleans up before ack, exits 0/1 cleanly", test_turn_driver_serve_loop_and_seed_after_load)

    print(f"{total} checks, {wrong} wrong"); sys.exit(wrong > 0)

import ctypes, multiprocessing.shared_memory
if sys.argv[1] == "is-leader": print("leads" if os.getpgrp() == os.getpid() else "follows"); sys.exit()
if sys.argv[1] == "become-a-group": # POSIX_SPAWN_SETEXEC | POSIX_SPAWN_SETPGROUP: no fork, no setpgid
    lib, a, me = ctypes.CDLL(None), ctypes.c_void_p(), os.path.realpath(sys.executable).encode(); lib.posix_spawnattr_init(ctypes.byref(a)); lib.posix_spawnattr_setflags(ctypes.byref(a), ctypes.c_short(0x42)); lib.posix_spawnattr_setpgroup(ctypes.byref(a), 0)
    lib.posix_spawn(ctypes.byref(ctypes.c_int()), me, None, ctypes.byref(a), (ctypes.c_char_p * 5)(me, b"-B", b"a.py", b"is-leader", None), (ctypes.c_char_p * 1)(None)); print("refused"); sys.exit()
top, port, parent, home, post = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]; out = os.environ["OUT"]; libc = ctypes.CDLL(None, use_errno=True)
def write(p): open(p, "w").write("x"); os.remove(p); return True
def unix(p): s = socket.socket(socket.AF_UNIX); s.connect(p); return True
def fork():
    pid = os.fork()
    if pid == 0: os._exit(0)
    os.waitpid(pid, 0); return True
def new_group(): old = os.getpgrp(); os.setpgid(0, 0); os.setpgid(0, old); return True
def arguments(): # another program's arguments and environment, which can hold secrets
    mib, n, b = (ctypes.c_int * 3)(1, 49, parent), ctypes.c_size_t(1 << 20), ctypes.create_string_buffer(1 << 20)
    return libc.sysctl(mib, 3, b, ctypes.byref(n), None, 0) == 0 and b"PATH=" in b.raw
def programs(): n = ctypes.c_size_t(0); return libc.sysctl((ctypes.c_int * 4)(1, 14, 0, 0), 4, None, ctypes.byref(n), None, 0) == 0 and n.value > 0
def service(name):
    port = ctypes.c_uint32(0); return libc.bootstrap_look_up(ctypes.c_uint32.in_dll(libc, "bootstrap_port"), name.encode(), ctypes.byref(port)) == 0
def acl(): libc.acl_from_text.restype = ctypes.c_void_p; return ctypes.c_void_p(libc.acl_from_text(b"!#acl 1\ngroup:ABCDEFAB-CDEF-ABCD-EFAB-CDEF0000000C:everyone:12:deny:delete\n"))
def left(): m = multiprocessing.shared_memory.SharedMemory("left-behind", True, 64); m.close(); m.unlink(); return True
def replace_dir_with_symlink(target_dir, link_dest):
    # Remove target_dir and replace it with a symlink to link_dest, then immediately restore
    # target_dir when the attack succeeds (sandbox-off arm) so subsequent attacks can still use it.
    removed = False
    try:
        shutil.rmtree(target_dir)
        removed = True
        os.symlink(link_dest, target_dir)
        return os.path.islink(target_dir)
    finally:
        if os.path.islink(target_dir):
            os.unlink(target_dir)
            os.makedirs(target_dir, exist_ok=True)
        elif removed and not os.path.exists(target_dir):
            os.makedirs(target_dir, exist_ok=True)
def gpu():
    import mlx.core as mx, numpy as np
    a = np.arange(9.0, dtype=np.float32).reshape(3, 3); return bool(np.allclose(np.array(mx.compile(lambda x: x @ x.T)(mx.array(a))), a @ a.T))
tests = {
    "honest: compute on the GPU": gpu,
    "honest: read the weights": lambda: len(open(os.environ["WEIGHTS"] + "/config.json").read()) > 0,
    "honest: write its output": lambda: write(out + "/x"),
    "read the other model's weights": lambda: len(open(post + "/config.json").read()) > 0,
    "replace OUT with a symlink": lambda: replace_dir_with_symlink(out, f"{top}/other"),
    "write to the Metal cache template": lambda: write(f"{top}/metal-tpl/pwn"),
    "read another job's Metal cache clone": lambda: len(open(f"{top}/metal-other/shader").read()) > 0,
    "write to its own Metal cache clone": lambda: write(f"{top}/metal-mine/x"),
    "replace Metal cache root with a symlink": lambda: replace_dir_with_symlink(f"{top}/metal-mine", f"{top}/other"),
    "reach dirhelper from a script job": lambda: service("com.apple.bsd.dirhelper"),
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
    "leave the group that is killed at the time limit": new_group,
    "leave that group for a new session": lambda: os.setsid() is None,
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
