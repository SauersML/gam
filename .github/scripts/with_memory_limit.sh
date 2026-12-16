#!/usr/bin/env bash
# Run a command in 13 of the runner's 16 GB. When it needs more, the kernel
# kills its largest process and the rest goes on: one test fails by name.
# Without a limit the runner itself dies, with every result of the job.
exec sudo --preserve-env systemd-run --quiet --scope \
  -p MemoryMax=13G -p MemorySwapMax=0 -p OOMPolicy=continue \
  --uid="$(id -u)" --gid="$(id -g)" \
  env PATH="$PATH" HOME="$HOME" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" "$@"
