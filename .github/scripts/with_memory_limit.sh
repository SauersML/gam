#!/usr/bin/env bash
# Run a command in 13 of the runner's 16 GB. When it needs more, the kernel
# kills its largest process and the rest goes on: one test fails by name.
# Without a limit the runner itself dies, with every result of the job.
set -euo pipefail
group=/sys/fs/cgroup/tests-$$
sudo mkdir "$group"
echo 13G | sudo tee "$group/memory.max" > /dev/null
echo 0 | sudo tee "$group/memory.swap.max" > /dev/null
echo $$ | sudo tee "$group/cgroup.procs" > /dev/null
exec "$@"
