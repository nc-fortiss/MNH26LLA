#!/usr/bin/env bash
# Run on YOUR computer (Git Bash). Copies code + data to the server in one stream.
#   bash cluster/upload.sh            # code + data (~1 GB, first time)
#   bash cluster/upload.sh code       # code only (after editing scripts)
set -euo pipefail
cd "$(dirname "$0")/.."

CODE="*.py cluster README.md RESULTS.md manifest.json"
DATA="train val models"

ssh gpusrv03 "mkdir -p ~/selene"
if [ "${1:-all}" = "code" ]; then
    tar cf - $CODE | ssh gpusrv03 "tar xf - -C ~/selene"
else
    tar cf - $CODE $DATA | ssh gpusrv03 "tar xf - -C ~/selene"
fi
ssh gpusrv03 "cd ~/selene && du -sh . && ls"
echo "upload done -> gpusrv03:~/selene"
