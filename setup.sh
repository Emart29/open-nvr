#!/usr/bin/env bash
# One-time setup of the OpenNVR GPU job runner on the GPU box.
#   curl -fsSLO https://raw.githubusercontent.com/Emart29/open-nvr/gpu-jobs/setup.sh
#   bash setup.sh
# It clones this branch, asks for the GitHub token (hidden, stored for
# this user only), checks it can push, and starts the runner in tmux.
set -euo pipefail
REPO_URL="https://github.com/Emart29/open-nvr.git"
DIR="$HOME/opennvr-gpu"
CRED="$HOME/.opennvr-gpu-credentials"

command -v git >/dev/null || { echo "git is missing: sudo apt-get install -y git"; exit 1; }
command -v tmux >/dev/null || { echo "tmux is missing: sudo apt-get install -y tmux"; exit 1; }
command -v python3 >/dev/null || { echo "python3 is missing"; exit 1; }
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'nvidia-smi not found')"

[ -d "$DIR/.git" ] || git clone -q --single-branch -b gpu-jobs "$REPO_URL" "$DIR"
cd "$DIR"

if [ ! -s "$CRED" ]; then
  read -rsp "Paste the GitHub token (input hidden), then Enter: " TOKEN </dev/tty; echo
  [ -n "$TOKEN" ] || { echo "No token given."; exit 1; }
  umask 077
  printf 'https://x-access-token:%s@github.com\n' "$TOKEN" > "$CRED"
  unset TOKEN
fi
chmod 600 "$CRED"
git config credential.helper "store --file $CRED"
git config user.name "opennvr-gpu-runner"
git config user.email "gpu-runner@opennvr.invalid"

if git push --dry-run -q origin HEAD:gpu-jobs 2>/dev/null; then
  echo "Token OK: the runner can push results."
else
  echo "The token cannot push to Emart29/open-nvr. Check it has Contents: Read and write on that repository."
  rm -f "$CRED"; exit 1
fi

tmux kill-session -t gpu 2>/dev/null || true
rm -f STOP
tmux new-session -d -s gpu "cd $DIR && python3 runner.py 2>&1 | tee -a $HOME/opennvr-gpu-runner.log"
echo "Runner started in tmux session 'gpu'. Watch it: tmux attach -t gpu (detach: Ctrl+B then D)."
echo "Stop it: touch $DIR/STOP. Remove the token afterwards: rm $CRED"
