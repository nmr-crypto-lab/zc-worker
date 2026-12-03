#!/bin/bash
# UI stand on a cheap CPU pod (no GPU, no models): the real app with placeholder generations (see stub.py).
# The template only installs git and clones the repo, then runs this. Needs ANTHROPIC_API_KEY for Pip.
# Code follows GitHub: every 20 s it pulls; page changes show on reload, server changes restart the server.
set -u
REF=${ZC_GIT_REF:-main}
GIT=/opt/zc-git
export ZC_STUB=1 ZC_MODE=pod ZC_ROOT=${ZC_ROOT:-/workspace/zc} ZC_LOGS=${ZC_LOGS:-/workspace/zc/logs}
export PYTHONPATH=$GIT/app
mkdir -p $ZC_ROOT/state $ZC_ROOT/output $ZC_LOGS
pip install -q --no-cache-dir fastapi uvicorn pillow pyyaml requests boto3 numpy 2>&1 | tail -1

( while true; do
    sleep 20
    cd $GIT || continue
    old=$(git rev-parse HEAD)
    git fetch -q --depth 1 origin "$REF" 2>/dev/null && git reset -q --hard FETCH_HEAD
    new=$(git rev-parse HEAD)
    if [ "$old" != "$new" ]; then
      echo "[stub] code $old -> $new"
      changed=$(git diff --name-only "$old" "$new" 2>/dev/null) || changed="?.py"
      if echo "$changed" | grep -q '\.py$\|models.yaml'; then
        echo "[stub] server code changed: restarting"; pkill -f 'ui_serve[r].py'
      fi
    fi
  done ) &

cd $GIT/app
while true; do python -u ui_server.py 2>&1 | tee -a $ZC_LOGS/ui.log; echo "[stub] ui_server exited, restarting in 2s"; sleep 2; done
