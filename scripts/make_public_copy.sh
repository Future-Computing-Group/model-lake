#!/usr/bin/env bash
# Make a cleaned copy of this repository for publication (supervisor review, item 13).
#
# The original repository on version.oulu.fi is NOT changed. The script:
#   1. clones the local repository into /tmp/model-lake-public.git,
#   2. lists the commits whose changes contain a public CSC address, a Rahti route,
#      a Hugging Face token, an access key or a private key (commit IDs only, no values),
#   3. lists the commits that ever contained .env or rclone.conf,
#   4. rewrites the history of the copy: removes .env and rclone.conf from every commit
#      and replaces the VM address, Rahti routes and tokens with placeholders,
#   5. scans the rewritten copy again, which must print nothing,
#   6. optionally runs gitleaks (Docker) with secrets redacted in its output.
#
# The VM address is read from OLLAMA_VM_HOST in .env, so that it is not written into
# this script. Requires: git, and git-filter-repo (pip install git-filter-repo).
#
# Usage:
#   bash scripts/make_public_copy.sh            # steps 1-5
#   bash scripts/make_public_copy.sh --gitleaks # also step 6
set -euo pipefail

REPO=/home/atif/Desktop/summer-internship/model-lake-modular
COPY=/tmp/model-lake-public.git
REPLACEMENTS=/tmp/model-lake-replacements.txt

# Public CSC address range, Rahti routes, Hugging Face tokens, AWS-style keys, private keys.
PATTERN='128\.214\.[0-9]+\.[0-9]+|rahtiapp\.fi|hf_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{12,}|PRIVATE KEY'

scan () {
  echo "  Commits whose changes match a forbidden pattern:"
  git -C "$1" log --all --format='    %h %ad %s' --date=short -E -G"$PATTERN" || true
  echo "  Commits that contain .env or rclone.conf:"
  git -C "$1" log --all --format='    %h %ad %s' --date=short -- .env '*rclone.conf' || true
}

command -v git-filter-repo >/dev/null || { echo "Install git-filter-repo first: pip install git-filter-repo"; exit 1; }

VM_HOST=$(grep '^OLLAMA_VM_HOST=' "$REPO/.env" | cut -d= -f2 || true)
[ -n "$VM_HOST" ] || { echo "Add OLLAMA_VM_HOST=<address> to $REPO/.env first (see .env.sample)."; exit 1; }

echo "1. Cloning into $COPY"
rm -rf "$COPY"
git clone --quiet --mirror "$REPO" "$COPY"

echo "2-3. Scan of the full history BEFORE cleaning"
scan "$COPY"

echo "4. Rewriting the history of the copy"
{
  echo "${VM_HOST}==>your-vm-address"
  echo 'regex:[A-Za-z0-9.-]+\.rahtiapp\.fi==>mlflow-route-removed'
  echo 'regex:hf_[A-Za-z0-9]{20,}==>HF_TOKEN_REMOVED'
  echo 'regex:AKIA[A-Z0-9]{12,}==>ACCESS_KEY_REMOVED'
} > "$REPLACEMENTS"
git -C "$COPY" filter-repo --force --quiet \
  --invert-paths --path .env --path-glob '*rclone.conf' \
  --replace-text "$REPLACEMENTS"
rm -f "$REPLACEMENTS"

echo "5. Scan of the full history AFTER cleaning (both lists must be empty)"
scan "$COPY"
if git -C "$COPY" log --all -p | grep -q -F "$VM_HOST"; then
  echo "  WARNING: the VM address is still present. Do not publish."; exit 1
fi
echo "  The VM address is no longer present in any commit."

if [ "${1:-}" = "--gitleaks" ]; then
  echo "6. gitleaks (secrets are redacted in the output)"
  docker run --rm -v "$COPY:/repo" zricethezav/gitleaks:latest git /repo --redact --verbose || true
fi

cat <<EOF

The cleaned copy is in $COPY. To publish it:
  1. Create an EMPTY, PRIVATE repository named model-lake in the Future-Computing-Group
     organisation on GitHub (no README, no licence file).
  2. git -C $COPY push --mirror git@github.com:Future-Computing-Group/model-lake.git
  3. Make the repository public only after the supervisor has checked it.
EOF
