#!/usr/bin/env bash
# Does the newest main compile, and does it keep the lints and the repository's rules?
# With FOLLOW=true it goes on to the newest main each time main has moved, and keeps its
# runner in between: waiting for a new one takes longer than a check. After 20 minutes
# without a new commit it gives the runner back. A job may take six hours, so after four
# and a half it asks for a successor, and it ends once a younger follower is at work.
# By hand and at night it looks at one commit. Each verdict is a check run on the commit
# it is about, with the errors in it. The exit code is that of the last commit.
#
# A check generates no code, so it can't see a crash while the compiler does that. In
# the gaps between the quick verdicts a follower therefore builds the usual test programs:
# always at the newest commit that compiles once the last build is done. That is the verdict
# `builds`. While a check runs, the build stands still: side by side it slowed the checks
# down even at the lowest priority.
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
  [ -z "$builder" ] || kill -STOP -- "-$builder" 2>/dev/null
  # `--locked` refuses a Cargo.lock the manifests have drifted from; a plain check
  # would rewrite it and pass, and the drift would first fail at publish time.
  # Whether main compiles and whether it is tidy are two verdicts: a warning is refused
  # by the second only, after every crate has been looked at. So neither takes the
  # RUSTFLAGS=-D warnings that warm-target exports.
  if run compiles env -u RUSTFLAGS cargo check --locked --workspace --all-targets --keep-going; then
    echo "$sha" > "$RUNNER_TEMP/compiles"
    run lints env -u RUSTFLAGS CARGO_BUILD_WARNINGS=deny cargo clippy --locked --workspace --all-targets --keep-going || bad=1
  else
    bad=1
  fi
  run rules pipx run pytest -q --noconftest tests/test_repository_rules.py || bad=1
  [ -z "$builder" ] || kill -CONT -- "-$builder" 2>/dev/null
}

build_tests() { # in the background, with a checkout, a target and temporary files of its own
  local last='' target code
  echo 1000 > /proc/self/oom_score_adj # if memory runs out, this gives way and not the quick check
  export RUNNER_TEMP=$RUNNER_TEMP/builds
  mkdir -p "$RUNNER_TEMP"
  git worktree add --quiet --detach "$RUNNER_TEMP/tree" && cd "$RUNNER_TEMP/tree" || return
  # The profile and the incremental build are those of answers.yml. The compiler's stack is
  # what everybody has.
  unset RUSTFLAGS RUST_MIN_STACK
  export CARGO_TARGET_DIR=$RUNNER_TEMP/target CARGO_INCREMENTAL=1
  # A cargo that stands still may hold the lock on Cargo's home, and the check would wait for
  # it forever. So this one has a home of its own, with the same downloads in it.
  mkdir -p "$RUNNER_TEMP/cargo"
  ln -s "${CARGO_HOME:-$HOME/.cargo}"/* "$RUNNER_TEMP/cargo/"
  export CARGO_HOME=$RUNNER_TEMP/cargo
  while sleep 10; do
    sha=$(cat "$RUNNER_TEMP/../compiles" 2>/dev/null)
    [ -n "$sha" ] && [ "$sha" != "$last" ] || continue
    if [ "$(df --output=avail -k . | tail -n 1)" -lt 6000000 ]; then
      echo "builds: under 6 GB free, no more test builds on this runner"
      return
    fi
    git checkout --quiet --force --detach "$sha" || continue
    last=$sha code=0
    : > "$RUNNER_TEMP/log"
    for target in "gam-terms --lib" "gam-solve --lib" "gam-models --lib" "gam-predict --lib" "gam --test suite"; do
      # shellcheck disable=SC2086
      cargo test --locked --no-run -p $target >> "$RUNNER_TEMP/log" 2>&1 || code=1
    done
    grep -q 'signal: 9' "$RUNNER_TEMP/log" || mark builds "$sha" "$code" "$RUNNER_TEMP/log"
  done
}

judged() { # does the commit have its verdict already?
  local verdict
  verdict=$(gh api "repos/$GITHUB_REPOSITORY/commits/$sha/check-runs?check_name=compiles" --jq '.check_runs[0].conclusion // empty')
  [ "$verdict" != success ] || echo "$sha" > "$RUNNER_TEMP/compiles"
  [ -n "$verdict" ]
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

bad=0 builder=''
sha=$(git rev-parse HEAD)
if [ "${FOLLOW:-false}" != true ]; then
  judge
  exit "$bad"
fi
export -f mark build_tests
setsid nice -n 19 bash -c build_tests &
builder=$!
trap 'kill -- "-$builder" 2>/dev/null' EXIT # between two checks, so it isn't standing still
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
