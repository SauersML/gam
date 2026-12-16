"""Delete the toolchains GitHub's Linux image ships and no job here uses (about 30 GB)."""

import shutil

for path in (
    "/opt/ghc",
    "/opt/hostedtoolcache",
    "/usr/local/lib/android",
    "/usr/local/share/boost",
    "/usr/share/dotnet",
):
    shutil.rmtree(path, ignore_errors=True)
print(f"{shutil.disk_usage('/').free / 1e9:.0f} GB free")
