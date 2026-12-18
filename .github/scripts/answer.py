#!/usr/bin/env python3
"""Answers questions about commits of this repository, one after another, on a runner that keeps its build.

A question is the ref refs/ask/questions/NAME, which only somebody who may push here can write: a commit with the
files `question.sh`, `sha` (the commit it asks about), `minutes` (its time limit) and `order` (0: a release waits
for it, 1: main is broken, 2: the rest). Its answer is the ref refs/ask/answers/NAME: `state.json`, `log`, and what the
question left in $OUT. While a question is being answered, its answer says "started", so a second runner takes
another one. Refs outside refs/heads and refs/tags start no workflow and no clone fetches them. Whoever asked
deletes the answer once it is read; what nobody fetched goes after two days.

Questions that measure time are the refs refs/ask/timed/NAME. Only a runner started with TIMED=1 takes them, and it takes nothing
else: what it keeps built is release-dev, optimized and without debug assertions, which shares nothing with the test build. The
optimized `gam` of the commit is built before the question's own time begins, because a new commit takes up to ten minutes.
Two such runners can differ in speed, so questions whose names begin with the same word, like fit-before and fit-after, go to the same one.

A question with a file `verdict` also gets its result written on the commit, as a check run of that name: this is how main gets the
verdict `builds`, for a crash of the compiler that a check can't see because it generates no code.

Each question finds exactly its commit's files, and compiles only what differs from the last one's. While none
waits, the runner builds the usual tests of the newest main, and drops that when a question comes. A question runs as
the user QUESTIONS_AS, who may not use sudo and can't look into this process: the token, which comes in on
standard input, stays with the git that talks to refs/ask. Two rules on top: a question installs nothing from
outside Cargo.lock, and no file that is published gets built here; both belong to other workflows. In a question, `tests ARGS` is
`cargo test --locked ARGS` with the tests' own lines in the log and everything in $OUT; it fails if no test ran.
The runner is given back after 20 minutes without a question, before five hours are over, or when its disk is nearly full.
"""
import json, os, re, shutil, signal, subprocess, sys, time, urllib.request

IDLE, LONGEST, ROOM = 20 * 60, 4.6 * 3600, 6e9
STAY = 30 * 60  # seconds at one commit while questions about others wait
BUILD = 15  # minutes at most for the build before a question that measures time
START, RUN = time.time(), os.environ.get("GITHUB_RUN_ID", "0")
ORIGIN = os.environ.get("ORIGIN") or f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}"
TEMP = os.environ["RUNNER_TEMP"]
MAIL = TEMP + "/mail.git"  # questions and answers have a repository of their own here
TOKEN = sys.stdin.readline().strip()
AS = os.environ.get("QUESTIONS_AS", "")
TIMED = bool(os.environ.get("TIMED")); QUESTIONS = "refs/ask/" + ("timed" if TIMED else "questions")
KEPT = ("PATH", "LANG", "CI", "CARGO_HOME", "RUSTUP_HOME", "RUSTFLAGS", "CARGO_INCREMENTAL")  # all a question gets to see
AS_BOT = {"GIT_AUTHOR_NAME": "answers", "GIT_AUTHOR_EMAIL": "answers@users.noreply.github.com"}
AS_BOT |= {k.replace("AUTHOR", "COMMITTER"): v for k, v in AS_BOT.items()}
if TOKEN:
    AS_BOT |= {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "url.https://x-access-token:%s@github.com/.insteadOf" % TOKEN,
               "GIT_CONFIG_VALUE_0": "https://github.com/"}
REMOVE = "import os, shutil, sys; p = sys.argv[1]; shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.unlink(p)"
PRELUDE = r"""tests() {
  local all code; all=$(mktemp "$OUT/tests-XXXXXX")
  cargo test --locked "$@" 2>&1 | tee "$all" |
    grep --line-buffered -E '^error|Finished|^running [1-9]|^test |^test result: [A-Z.a-z]+ [1-9]' | cut -c1-300
  code=${PIPESTATUS[0]}
  if grep -qE '^running ' "$all"; then grep -A4 'panicked at' "$all" | cut -c1-900 | head -n 80
  else tail -n 40 "$all" | cut -c1-600; fi
  grep -qE '^test result: [A-Za-z]+\. ([1-9]|0 passed; [1-9])' "$all" || { echo "no test ran"; [ "$code" != 0 ] || code=9; }
  return "$code"
}
"""


USUAL = """for target in "gam-terms --lib" "gam-solve --lib" "gam-models --lib" "gam-inference --lib" "gam --test suite"
do cargo test --locked --no-run -p $target; done"""
if TIMED: USUAL = USUAL.replace("--no-run", "--no-run --profile release-dev")


def asker(*args, **env):
    """The command that runs ARGS as the user questions run as, with a small environment."""
    env = {k: os.environ[k] for k in KEPT if k in os.environ} | env
    return [*(["sudo", "-n", "-H", "-u", AS] if AS else []), "env", *(f"{k}={v}" for k, v in env.items()), *args]


def mail(*args, **more):
    p = subprocess.run(["git", "-C", MAIL, *args], capture_output=True, text=True, env=os.environ | AS_BOT, **more)
    if p.returncode and TOKEN: p.stderr = p.stderr.replace(TOKEN, "TOKEN")
    return p


def commit(folder, before=""):
    """The folder's files as a commit that follows what the answer's ref held before."""
    index = {"GIT_INDEX_FILE": TEMP + "/mail.index", "GIT_WORK_TREE": folder}
    if os.path.exists(index["GIT_INDEX_FILE"]): os.unlink(index["GIT_INDEX_FILE"])
    for args in (["add", "-A", "-f", "."], ["write-tree"]):
        p = subprocess.run(["git", "--git-dir", MAIL, *args], cwd=folder, env=os.environ | AS_BOT | index, capture_output=True, text=True, check=True)
    return mail("commit-tree", p.stdout.strip(), "-m", "answer", *(["-p", before] if before else [])).stdout.strip()


def state(name, **facts):
    """A new, empty folder for the answer, holding only what is known by now."""
    folder = f"{TEMP}/answer"; shutil.rmtree(folder, ignore_errors=True); os.makedirs(folder)
    with open(folder + "/state.json", "w") as f: json.dump({"name": name, "run": RUN, "time": int(time.time()), **facts}, f)
    return folder


def word(name): return re.split("[-.]", name)[0]


def look():
    """The questions nobody is answering, the next one first: (name, its commit, the answer to replace)."""
    # The answers first: a question that another runner finishes between the two calls is gone from the second one. The other way
    # round it would look open beside its finished answer, be done again, and that answer be lost.
    p = mail("ls-remote", ORIGIN, "refs/ask/answers/*")
    if p.returncode: print("ls-remote:", p.stderr.strip(), flush=True); return []
    taken = dict(reversed(l.split("\t")) for l in p.stdout.splitlines())
    p = mail("fetch", "-q", "--prune", "--no-tags", ORIGIN, f"+{QUESTIONS}/*:{QUESTIONS}/*")
    if p.returncode: print("fetch:", p.stderr.strip(), flush=True); return []
    found, elsewhere, theirs = [], set(), set()
    for line in mail("for-each-ref", "--sort=creatordate", "--format=%(objectname) %(refname)", QUESTIONS).stdout.splitlines():
        oid, ref = line.split(); name = ref[len(QUESTIONS) + 1:]; old = taken.get("refs/ask/answers/" + name, "")
        if old:  # someone is at it, unless that runner has died
            mail("fetch", "-q", "--no-tags", ORIGIN, old)
            try: s = json.loads(mail("show", old + ":state.json").stdout); alive = s["state"] == "started" and time.time() < s["time"] + 60 * (s["minutes"] + BUILD * TIMED) + 600
            except (ValueError, KeyError): continue  # it changed just now: the next look knows more
            if alive: elsewhere.add(s["sha"]); theirs.add(word(name)); continue
        found.append((name, oid, old))
    if TIMED: found = [f for f in found if word(f[0]) == at or word(f[0]) not in theirs]
    def turn(question):  # among equals first what is built here, but no longer than STAY; last what another runner is building; else the oldest
        sha = mail("show", question[1] + ":sha").stdout.strip()
        return mail("show", question[1] + ":order").stdout.strip() or "2", TIMED and word(question[0]) != at, 0 if sha == here and time.time() - came < STAY else 2 if sha in elsewhere and sha != here else 1
    return sorted(found, key=turn)


def write_on_commit(name, sha, good, text):
    """A check run, beside those of check_main.sh."""
    said = {"name": name, "head_sha": sha, "status": "completed", "conclusion": "success" if good else "failure",
            "details_url": f"{ORIGIN}/actions/runs/{RUN}", "output": {"title": f"{name}: {'success' if good else 'failure'}", "summary": sha, "text": text[-60000:]}}
    ask = urllib.request.Request(f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}/check-runs", json.dumps(said).encode(),
                                 {"Authorization": "Bearer " + TOKEN, "Accept": "application/vnd.github+json"})
    try: urllib.request.urlopen(ask, timeout=60).close()
    except OSError as e: print("check run:", e, flush=True)


def sweep():
    """Answers nobody fetched for two days."""
    for line in mail("ls-remote", ORIGIN, "refs/ask/answers/*").stdout.splitlines():
        oid, ref = line.split("\t"); mail("fetch", "-q", "--no-tags", "--filter=blob:none", ORIGIN, oid)
        when = mail("show", "-s", "--format=%ct", oid).stdout.strip()
        if when.isdigit() and time.time() - int(when) > 2 * 86400: mail("push", "-q", f"--force-with-lease={ref}:{oid}", ORIGIN, ":" + ref)


def own(folder, user):
    """Hands a folder to the user questions run as, or back."""
    if AS: subprocess.run(["sudo", "-n", "chown", "-R", user or str(os.getuid()), folder], check=True)


def checkout(sha):
    here = lambda *args: subprocess.run(asker("git", *args), capture_output=True, text=True)
    if here("cat-file", "-e", sha + "^{commit}").returncode:
        p = here("fetch", "-q", "--depth=1", ORIGIN, sha)
        if p.returncode: return p.stderr
    p = here("checkout", "-q", "--force", "--detach", sha)
    if p.returncode: return p.stderr
    for left in here("ls-files", "-z", "--others", "--directory").stdout.split("\0"):  # what the last question left, but not its build
        if left and left != "target/": subprocess.run(asker("python3", "-I", "-c", REMOVE, left.rstrip("/")))


def end(p, grace):
    """Ends the process and whatever else the questions' user still runs."""
    for s, wait in (("TERM", grace), ("KILL", 1)):
        if AS: subprocess.run(["sudo", "-n", "pkill", "-" + s, "-u", AS])
        else:
            try: os.killpg(p.pid, getattr(signal, "SIG" + s))
            except (ProcessLookupError, PermissionError): pass  # nothing is left
        time.sleep(wait)
    p.wait()


def ahead():
    """Starts the usual test builds at the newest main, unless they are there; the process, if one is needed."""
    global built, here, came
    main = mail("ls-remote", ORIGIN, "refs/heads/main").stdout[:40]
    if not main or main == built or checkout(main): return None
    built = here = main; came = time.time(); print(f"builds main {main} ahead", flush=True)
    return subprocess.Popen(asker("bash", "-c", USUAL), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, start_new_session=True)


def processors():
    """(time spent, time idle) of all processors so far; nothing where there is no /proc."""
    if not os.path.exists("/proc/stat"): return 0, 0
    n = [int(x) for x in open("/proc/stat").readline().split()[1:9]]; idle = n[3] + n[4]
    return sum(n) - idle, idle


def answer(name, oid, old):
    global here, at, came
    part = lambda f: mail("show", f"{oid}:{f}").stdout
    sha, minutes, asked = part("sha").strip(), min(int(part("minutes") or 15), 15), int(mail("show", "-s", "--format=%ct", oid).stdout)
    facts = {"sha": sha, "minutes": minutes, "waited": int(time.time()) - asked}
    claim = commit(state(name, state="started", **facts), old)
    if mail("push", "-q", f"--force-with-lease=refs/ask/answers/{name}:{old}", ORIGIN, f"{claim}:refs/ask/answers/{name}").returncode: return  # another runner was faster
    at = word(name); began = time.time(); busy, idle = processors(); print(f"== {name} at {sha}, waited {facts['waited']} s", flush=True)
    folder = state(name, state="answered", **facts); out = TEMP + "/out"; tmp = TEMP + "/tmp"
    for d in (out, tmp): shutil.rmtree(d, ignore_errors=True); os.makedirs(d); own(d, AS)
    if sha != here: here, came = sha, time.time()
    trouble = checkout(sha) if re.fullmatch("[0-9a-f]{40}", sha) else "not a full commit number"
    script = mail("show", oid + ":question.sh")  # an empty file would end with 0, as if all were well
    with open(folder + "/log", "w") as log:
        if trouble: log.write(f"the commit can't be checked out: {trouble}"); code = 128
        elif script.returncode or not script.stdout.strip(): log.write(f"the script can't be read, nothing was run: {script.stderr.strip() or 'it is empty'}"); code = 128
        else:
            with open(TEMP + "/question.sh", "w") as f: f.write(script.stdout)
            with open(TEMP + "/prelude.sh", "w") as f: f.write(PRELUDE)
            if TIMED:
                start = time.time(); p = subprocess.Popen(asker("cargo", "build", "--locked", "--profile", "release-dev", "-p", "gam-cli"),
                                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, start_new_session=True)
                try: p.wait(60 * BUILD)
                except subprocess.TimeoutExpired: pass  # the question goes on from what is there
                end(p, 1); log.write(f"optimized gam of this commit: {'ready' if p.returncode == 0 else 'NOT BUILT'} after {time.time() - start:.0f} s, not counted in the question's time\n"); log.flush()
            p = subprocess.Popen(asker("bash", TEMP + "/question.sh", OUT=out, TMPDIR=tmp, ASK=name, BASH_ENV=TEMP + "/prelude.sh"),
                                 stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            try: code = p.wait(60 * minutes)
            except subprocess.TimeoutExpired: code = "cut off"
            end(p, 10 if code == "cut off" else 1)
    for d in (out, tmp): own(d, "")
    busy, idle = (b - a for a, b in zip((busy, idle), processors()))
    text = open(folder + "/log", errors="replace").read()
    if len(text) > 4e6: text = text[:1_000_000] + "\n[... cut ...]\n" + text[-3_000_000:]; open(folder + "/log", "w").write(text)
    size = sum(os.path.getsize(os.path.join(d, x)) for d, _, names in os.walk(out) for x in names)
    if size < 50e6: shutil.copytree(out, folder + "/out", symlinks=True)
    s = json.load(open(folder + "/state.json"))
    first = lambda *args: subprocess.run(asker(*args), capture_output=True, text=True).stdout.strip()
    s |= {"compiler": first("rustc", "--version"), "machine": f"{os.cpu_count()} x " + first("sed", "-n", "s/^model name.*: //p;T;q", "/proc/cpuinfo"), "exit": code, "seconds": round(time.time() - began), "busy": round(busy / max(1, busy + idle), 2), "built": re.findall(r"Finished .* in ([\dmhs. ]+)", text), "out": size, "free": shutil.disk_usage(".").free}
    with open(folder + "/state.json", "w") as f: json.dump(s, f)
    print(text[-20000:]); print(f"== {name}: {code}, {s['seconds']} s, built in {s['built']}, {s['free'] / 1e9:.1f} GB free", flush=True)
    if part("verdict") and code != "cut off": write_on_commit(part("verdict").strip(), sha, code == 0, text)
    for wait in (5, 20, 60, 0):
        p = mail("push", "-q", "--atomic", f"--force-with-lease=refs/ask/answers/{name}:{claim}", f"--force-with-lease={QUESTIONS}/{name}:{oid}",
                 ORIGIN, f"{commit(folder, claim)}:refs/ask/answers/{name}", f":{QUESTIONS}/{name}")
        if p.returncode == 0: return
        print("push:", p.stderr.strip(), flush=True)
        there = mail("ls-remote", ORIGIN, QUESTIONS + "/*")
        if there.returncode == 0 and f"{QUESTIONS}/{name}" not in there.stdout.split():  # it was withdrawn: only this runner's own claim goes
            mail("push", "-q", f"--force-with-lease=refs/ask/answers/{name}:{claim}", ORIGIN, f":refs/ask/answers/{name}"); return
        time.sleep(wait)


subprocess.run(["git", "init", "-q", "--bare", MAIL], check=True)
if "--give-back" in sys.argv:  # this runner was ended in the middle of a question: it waits again, now and not only when its time is up
    for line in mail("ls-remote", ORIGIN, "refs/ask/answers/*").stdout.splitlines():
        oid, ref = line.split("\t"); mail("fetch", "-q", "--no-tags", ORIGIN, oid)
        s = json.loads(mail("show", oid + ":state.json").stdout or "{}")
        if (s.get("state"), s.get("run")) == ("started", RUN):
            mail("push", "-q", f"--force-with-lease={ref}:{oid}", ORIGIN, ":" + ref); print("given back:", s["name"])
    sys.exit()
sweep(); last, came, here, at, built, build = time.time(), 0, "", "", "", None
while time.time() - last < IDLE and time.time() - START < LONGEST and shutil.disk_usage(".").free > ROOM:
    waiting = look()
    if waiting:
        if build: end(build, 1); built = built if build.returncode == 0 else ""; build = None
        answer(*waiting[0]); last = time.time()
        continue
    if not build or build.poll() is not None: build = ahead()
    time.sleep(15)
print(f"ends after {(time.time() - START) / 60:.0f} min, {shutil.disk_usage('.').free / 1e9:.1f} GB free")
