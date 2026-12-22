# One agent, started by `lab ask`. It runs outside the sandbox with its own tools off; `execute` is all it can do.
# Working folder, home and the rest of the machine are set by the unit in lab.sh. Sign-ins stay in $HOME.
trap 'echo "$?" >"/srv/lab/runs/$RUN/trace/$N.exit"' EXIT
[ "$MODEL" != default ] || MODEL=''; [ "$EFFORT" != default ] || EFFORT=''; [ "$CONTINUE" = yes ] || CONTINUE=''
prompt=$(cat); server="{\"command\":\"$CORE\",\"args\":[\"execute\",\"$RUN\",\"/run/lab/$RUN.exec\",\"/srv/lab/runs/$RUN/trace/execute.jsonl\",\"$LIMITS\"]}"
extra=()
case $CLI in
shell) # no model: the request is the command
  jq -cn --arg c "$prompt" '{jsonrpc: "2.0", id: 1, method: "tools/call", params: {name: "execute", arguments: {command: $c, timeout: 3600}}}' |
    "$CORE" execute "$RUN" "/run/lab/$RUN.exec" "/srv/lab/runs/$RUN/trace/execute.jsonl" "$LIMITS" | jq -ce '., (.result.isError | not)' ;;
claude)
  echo "{\"mcpServers\":{\"sandbox\":$server}}" >mcp.json
  [ -z "$MODEL" ] || extra+=(--model "$MODEL"); [ -z "$EFFORT" ] || extra+=(--effort "$EFFORT"); [ -z "$CONTINUE" ] || extra+=(--continue)
  claude -p --tools "" --strict-mcp-config --mcp-config mcp.json --allowedTools mcp__sandbox__execute --setting-sources "" \
    --output-format stream-json --verbose "${extra[@]}" <<<"$prompt" ;;
codex)
  [ -z "$MODEL" ] || extra+=(-m "$MODEL"); [ -z "$EFFORT" ] || extra+=(-c "model_reasoning_effort=\"$EFFORT\""); [ -z "$CONTINUE" ] || extra+=(resume --last)
  codex exec --skip-git-repo-check --ignore-user-config -s read-only --json \
    --disable shell_tool --disable unified_exec --disable view_image --disable apps --disable plugins --disable multi_agent \
    --disable computer_use --disable browser_use --disable image_generation \
    -c "mcp_servers.sandbox.command=\"$CORE\"" -c 'mcp_servers.sandbox.default_tools_approval_mode="approve"' -c 'mcp_servers.sandbox.tool_timeout_sec=3700' \
    -c "mcp_servers.sandbox.args=[\"execute\",\"$RUN\",\"/run/lab/$RUN.exec\",\"/srv/lab/runs/$RUN/trace/execute.jsonl\",\"$LIMITS\"]" "${extra[@]}" - <<<"$prompt" ;;
agy)
  mkdir .agents; echo "{\"mcpServers\":{\"sandbox\":$server}}" >.agents/mcp_config.json
  cat >settings.json <<JSON
{"toolPermission":"always-proceed","allowNonWorkspaceAccess":false,"trustedWorkspaces":["$PWD"],
 "permissions":{"allow":["mcp(sandbox/*)"],"ask":[],"deny":["command(*)","read_file(*)","write_file(*)","read_url(*)","execute_url(*)","download_url(*)"]}}
JSON
  [ -z "$MODEL" ] || extra+=(--model "$MODEL"); [ -z "$EFFORT" ] || extra+=(--effort "$EFFORT"); [ -z "$CONTINUE" ] || extra+=(--continue)
  agy --no-server --settings settings.json --output-format stream-json "${extra[@]}" --print "$prompt" </dev/null ;;
esac
