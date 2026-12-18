#!/usr/bin/env bash
# Does the newest main compile, and does it keep the lints and the repository's rules?
# With FOLLOW=true it goes on to the newest main each time main has moved, and keeps its
# runner in between: waiting for a new one takes longer than a check. After 20 minutes
# without a new commit it gives the runner back. A job may take six hours, so after four
# and a half it asks for a successor, and it ends once a younger follower is at work.
# By hand and at night it looks at one commit. Each verdict is a check run on the commit
# it is about, with the errors in it. The exit code is that of the last commit.
#
# A check generates no code, so it can't see a crash while the compiler does that. For that
# an answering runner builds the usual test programs from time to time (answer.py), and
# writes the verdict `builds`.
set -uo pipefail

mark() { # NAME COMMIT EXIT-CODE LOG
  local conclusion=success
  [ "$3" -eq 0 ] || conclusion=failure
  python3 - "$4" > "$RUNNER_TEMP/errors" <<'PY'
import re, sys
# The errors, then the warnings, so that a leftover is known at once.
text = re.sub(r"\x1b\[[0-9;]*m", "", open(sys.argv[1], errors="replace").read())
blocks = re.split(r"\n(?=(?:error|warning)(?:\[|:)|E   |FAILED |\s*(?:Checking|Compiling|Finished) )", text)
errors = [b for b in blocks if re.match(r"error|E   |FAILED ", b)]
warnings = [b for b in blocks if b.startswith("warning") and "--> " in b]
print("\n".join(dict.fromkeys(errors + warnings))[:60000])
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

judge() { # all checks of the commit that is checked out; sets `bad`
  bad=0
  # `--locked` refuses a Cargo.lock the manifests have drifted from; a plain check
  # would rewrite it and pass, and the drift would first fail at publish time.
  # Whether main compiles and whether it is tidy are two verdicts: a warning is refused
  # by the second only, after every crate has been looked at. So neither takes the
  # RUSTFLAGS=-D warnings that warm-target exports.
  if run compiles env -u RUSTFLAGS cargo check --locked --workspace --all-targets --keep-going; then
    run lints env -u RUSTFLAGS CARGO_BUILD_WARNINGS=deny cargo clippy --locked --workspace --all-targets --keep-going || bad=1
  else
    bad=1
  fi
  run rules pipx run pytest -q --noconftest tests/test_repository_rules.py || bad=1
}

judged() { # does the commit have its verdict already?
  [ -n "$(gh api "repos/$GITHUB_REPOSITORY/commits/$sha/check-runs?check_name=compiles" --jq '.check_runs[0].conclusion // empty')" ]
}

younger() { # the jobs of followers that were started after this one and have a runner
  local run
  for run in $(gh api "repos/$GITHUB_REPOSITORY/actions/workflows/cross-check.yml/runs?status=in_progress&per_page=100" --jq \
    ".workflow_runs[] | select(.id > $GITHUB_RUN_ID and .display_title == \"Follow main\") | .id"); do
    # A run that still waits counts as in progress once a verdict was written on its
    # commit, because GitHub files check runs under it. Only a job with a runner has steps.
    gh api "repos/$GITHUB_REPOSITORY/actions/runs/$run/jobs" --jq \
      '.jobs[] | select(.status == "in_progress" and (.steps | length) > 0) | .id'
  done
}

bad=0
sha=$(git rev-parse HEAD)
if [ "${FOLLOW:-false}" != true ]; then
  judge
  exit "$bad"
fi
judged || judge
looked=$SECONDS moved=$SECONDS successor='' seen=''
while [ "$SECONDS" -lt 19800 ]; do
  newest=$(git ls-remote origin refs/heads/main | cut -f1)
  if [ -n "$newest" ] && [ "$newest" != "$sha" ] &&
    git fetch --quiet --depth=2 origin "$newest" && git checkout --quiet --force --detach "$newest"; then
    sha=$newest
    judge
    moved=$SECONDS
  else
    [ $((SECONDS - moved)) -lt 1200 ] || break
    sleep 30
  fi
  [ $((SECONDS - looked)) -ge 120 ] || continue
  looked=$SECONDS
  if [ -z "$successor" ] && [ "$SECONDS" -gt 16200 ]; then
    gh workflow run cross-check.yml -R "$GITHUB_REPOSITORY" --ref main -f follow=true && successor=asked
  fi
  # Seen twice, it has had two minutes to restore its build and can take over.
  now=$(younger)
  if [ -n "$seen" ] && [ -n "$now" ]; then break; fi
  seen=$now
done
exit "$bad"
