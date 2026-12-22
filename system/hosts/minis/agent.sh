# One agent, started by `lab ask`. It runs outside the computer with its own tools off; `execute` is all it can do.
# Left on, a CLI's own web search would reach past its computer's network, and its subagents would work unrecorded. tests/clis.py checks.
# Working folder, home and the rest of the machine are set by the unit in lab.sh. Sign-ins stay in $HOME.
# A request has finished only if its CLI ended well and had been given `execute`, its computer outlived it, and its work is on the disk.
given=/srv/lab/runs/$RUN/trace/$NAME.given; rm -f "$given"
end() { code=$?; [ "$code" != 0 ] || [ -e "$given" ] || code=69; rm -f "$given"; [ "$code" != 0 ] || "$CORE" sync "/run/lab/$RUN/vsock" || code=75
  out="/srv/lab/runs/$RUN/trace/$NAME-$N.exit"; sync -f "$(dirname "$out")"; echo "$code" >"$out"; sync "$out"; } # the conversation first, so a power cut can't keep one without the other
trap end EXIT
[ "$CONTINUE" = yes ] || CONTINUE=''
log="/srv/lab/runs/$RUN/trace/$NAME.jsonl"
prompt=$(cat); server="{\"command\":\"$CORE\",\"args\":[\"execute\",\"$RUN\",\"$NAME\",\"/run/lab/$RUN/vsock\",\"$log\",\"$ABOUT\"]}"
case $CLI in
shell) # no model: the request is the command
  jq -cn --arg c "$prompt" '{jsonrpc: "2.0", id: 1, method: "tools/call", params: {name: "execute", arguments: {command: $c, timeout: 3600}}}' |
    "$CORE" execute "$RUN" "$NAME" "/run/lab/$RUN/vsock" "$log" "$ABOUT" | jq -ce '., (.result.isError | not)' ;;
claude)
  echo "{\"mcpServers\":{\"computer\":$server}}" >mcp.json
  extra=(--model "$MODEL" --effort "$EFFORT"); [ -z "$CONTINUE" ] || extra+=(--continue)
  claude -p --tools "" --strict-mcp-config --mcp-config mcp.json --allowedTools mcp__computer__execute --setting-sources "" \
    --output-format stream-json --verbose "${extra[@]}" <<<"$prompt" ;;
codex)
  extra=(-m "$MODEL" -c "model_reasoning_effort=\"$EFFORT\""); if [ -z "$CONTINUE" ]; then extra+=(--no-subagents); else extra+=(resume --last); fi # it keeps that choice
  codex exec --skip-git-repo-check --ignore-user-config -s read-only --json \
    --disable shell_tool --disable unified_exec --disable view_image --disable apps --disable plugins --disable multi_agent \
    --disable computer_use --disable browser_use --disable image_generation --disable multi_agent_v2 \
    --disable sleep_tool --disable goals --disable default_mode_request_user_input -c 'web_search="disabled"' -c 'approval_policy="never"' \
    -c 'include_permissions_instructions=false' -c 'skills.include_instructions=false' \
    -c "mcp_servers.computer.command=\"$CORE\"" -c 'mcp_servers.computer.default_tools_approval_mode="approve"' -c 'mcp_servers.computer.tool_timeout_sec=3700' \
    -c "mcp_servers.computer.args=[\"execute\",\"$RUN\",\"$NAME\",\"/run/lab/$RUN/vsock\",\"$log\",\"$ABOUT\"]" "${extra[@]}" - <<<"$prompt" ;;
agy)
  mkdir -p .agents/agents; echo "{\"mcpServers\":{\"computer\":${server%?},\"tools\":{\"execute\":{\"eager\":true}}}}}" >.agents/mcp_config.json
  printf -- '---\nname: only\ndescription: Works in its computer.\nmainAgent: true\nexcludeDefaultComponents: true\ntools: []\n---\nYou work in one computer, through execute.\n' >.agents/agents/only.md
  cat >settings.json <<JSON
{"toolPermission":"always-proceed","allowNonWorkspaceAccess":false,"trustedWorkspaces":["$PWD"],
 "permissions":{"allow":["mcp(computer/*)"],"ask":[],"deny":["command(*)","read_file(*)","write_file(*)","read_url(*)","execute_url(*)","download_url(*)"]}}
JSON
  extra=(--agent only --model "$MODEL" --effort "$EFFORT"); [ -z "$CONTINUE" ] || extra+=(--continue)
  agy --no-server --settings settings.json --output-format stream-json "${extra[@]}" --print "$prompt" </dev/null ;;
esac
