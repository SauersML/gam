#!/usr/bin/env bash
# Does the newest main compile, and does it keep the lints and the repository's rules?
# After a push it goes on to the newest main each time main has moved, and gives its
# runner back when nothing was pushed for an hour: waiting for a new runner takes longer
# than a check. By hand and at night it looks at one commit. Each verdict is a check run
# on the commit it is about, with the errors in it. The exit code is that of the last
# commit.
set -uo pipefail

mark() { # NAME COMMIT EXIT-CODE LOG
  local conclusion=success
  [ "$3" -eq 0 ] || conclusion=failure
  python3 - "$4" > "$RUNNER_TEMP/errors" <<'PY'
import re, sys
text = re.sub(r"\x1b\[[0-9;]*m", "", open(sys.argv[1], errors="replace").read())
blocks = re.split(r"\n(?=(?:error|warning)(?:\[|:)|E   |FAILED |\s*(?:Checking|Compiling|Finished) )", text)
print("\n".join(dict.fromkeys(b for b in blocks if re.match(r"error|E   |FAILED ", b)))[:60000])
PY
  jq -n --arg name "$1" --arg sha "$2" --arg conclusion "$conclusion" --rawfile text "$RUNNER_TEMP/errors" \
    --arg url "$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID" \
    '{name: $name, head_sha: $sha, status: "completed", conclusion: $conclusion, details_url: $url,
      output: {title: "\($name): \($conclusion)", summary: $sha, text: $text}}' |
    gh api "repos/$GITHUB_REPOSITORY/check-runs" --input - --jq '"\(.name) \(.conclusion) \(.head_sha)"'
}

run() { # NAME COMMAND...
  local name=$1 code
  shift
  "$@" 2>&1 | tee "$RUNNER_TEMP/log"
  code=${PIPESTATUS[0]}
  mark "$name" "$sha" "$code" "$RUNNER_TEMP/log"
  return "$code"
}

sha=$(git rev-parse HEAD)
if [ "$GITHUB_EVENT_NAME" = push ] &&
  [ "$(gh api "repos/$GITHUB_REPOSITORY/commits/$sha/check-runs?check_name=compiles" --jq .total_count)" != 0 ]; then
  echo "$sha has its verdict already"
  exit 0
fi
while :; do
  bad=0
  # `--locked` refuses a Cargo.lock the manifests have drifted from; a plain check
  # would rewrite it and pass, and the drift would first fail at publish time.
  if run compiles cargo check --locked --workspace --all-targets --keep-going; then
    run lints cargo clippy --locked --workspace --all-targets --keep-going || bad=1
  else
    bad=1
  fi
  run rules pipx run pytest -q --noconftest tests/test_repository_rules.py || bad=1
  [ "$GITHUB_EVENT_NAME" = push ] || exit "$bad"
  still=$SECONDS
  while :; do
    # Another run takes over after five hours; a job may take six.
    if [ "$SECONDS" -gt 18000 ] || [ $((SECONDS - still)) -gt 3600 ]; then exit "$bad"; fi
    newest=$(git ls-remote origin refs/heads/main | cut -f1)
    if [ -n "$newest" ] && [ "$newest" != "$sha" ]; then break; fi
    sleep 30
  done
  git fetch --quiet --depth=2 origin "$newest" || exit 1
  git checkout --quiet --force --detach "$newest"
  sha=$newest
done
