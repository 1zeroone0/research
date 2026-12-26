#!/bin/sh
# run.sh STAGE: review once. STAGE go: submit the reviewed bytes. STAGE chat: reattach.
set -eu
cd "$(dirname "$0")/../../.."
exec /usr/bin/python3 -I -u system/hosts/mac/run.py "$@"
