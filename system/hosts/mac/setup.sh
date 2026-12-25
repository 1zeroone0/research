#!/bin/sh
# Make this Mac match system/hosts/mac: Inkling's own Python, the programs, and the two that start with the Mac:
#   collect   takes Inkling jobs from the Minisforum and computes them
#   copy      keeps second copies of everything that can't be rebuilt
# Safe to run again. "setup.sh off" stops both and takes them away.
set -eu; cd "$(dirname "$0")/../../.."; top=$PWD; agents=$HOME/Library/LaunchAgents; log=$HOME/Library/Logs
for name in collect copy; do launchctl bootout "gui/$(id -u)/research.$name" 2>/dev/null || true; rm -f "$agents/research.$name.plist"; done
[ "${1-}" != off ] || exit 0

# Compiled now, because a job may not write there: a turn would compile all of mlx_vlm again each time.
export UV_PYTHON_INSTALL_DIR="$top/data/python/versions" UV_PROJECT_ENVIRONMENT="$top/data/python/packages"
uv sync --quiet --locked --managed-python --link-mode copy --compile-bytecode --project system/hosts/mac/python
cargo build --quiet --release -p lab-collect -p lab-engine --bin lab-collect --bin lab-board --manifest-path system/Cargo.toml
# A copy, so building again can't change a program that is running.
mkdir -p "$HOME/.local/bin"
cp system/target/release/lab-collect "$HOME/.local/bin/.lab-collect.new"; mv "$HOME/.local/bin/.lab-collect.new" "$HOME/.local/bin/lab-collect"
cp system/target/release/lab-board "$HOME/.local/bin/.lab-board.new"; mv "$HOME/.local/bin/.lab-board.new" "$HOME/.local/bin/lab-board"
# Pre-warm and verify the private Metal shader cache template used by built-in turns (non-fatal if checkpoints are absent).
if [ -d "$top/data/inkling/shared/checkpoints/Inkling-2-Mini" ]; then
  "$HOME/.local/bin/lab-collect" warm-metal-cache "$top/system/hosts/mac/collect.json" post || echo "warning: warm-metal-cache failed; turns will fall back to no cache" >&2
fi

for d in "$HOME"/Library/CloudStorage/GoogleDrive-*/"My Drive"; do # its name holds an address, so it stays out of Git
  [ -d "$d" ] || { echo "Google Drive isn't set up on this Mac" >&2; exit 1; }
  mkdir -p "$d/research/runs"; echo "$d/research" >data/drive
done

start() { # NAME WHEN COMMAND...
  name=$1 when=$2; shift 2
  { echo '<?xml version="1.0" encoding="UTF-8"?><plist version="1.0"><dict>'
    echo "<key>Label</key><string>research.$name</string><key>RunAtLoad</key><true/>$when<key>ProgramArguments</key><array>"
    for a in "$@"; do echo "<string>$a</string>"; done; echo '</array>'
    echo "<key>EnvironmentVariables</key><dict><key>PATH</key><string>/usr/bin:/bin:/usr/sbin:/sbin</string></dict>"
    echo "<key>StandardOutPath</key><string>$log/research.$name.log</string><key>StandardErrorPath</key><string>$log/research.$name.log</string></dict></plist>"; } >"$agents/research.$name.plist"
  plutil -lint -s "$agents/research.$name.plist"; launchctl bootstrap "gui/$(id -u)" "$agents/research.$name.plist"
}
start collect '<key>KeepAlive</key><true/><key>ProcessType</key><string>Interactive</string>' "$HOME/.local/bin/lab-collect" collect "$top/system/hosts/mac/collect.json"
start copy '<key>StartInterval</key><integer>600</integer><key>LowPriorityIO</key><true/>' /bin/sh "$top/system/hosts/mac/copy.sh"
