#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$root"
ventura_version='^13\.([0-9]{1,2})(\.[0-9]+)?$'
if [[ "$(/usr/bin/uname -s)" != Darwin || "$(/usr/bin/uname -m)" != x86_64 ]] ||
   ! [[ "$(/usr/bin/sw_vers -productVersion)" =~ $ventura_version ]] ||
   (( 10#${BASH_REMATCH[1]} < 5 )); then
    echo "Use an Intel x86_64 Mac on macOS Ventura 13.5 or later in the 13.x series." >&2
    exit 2
fi
features="$(/usr/sbin/sysctl -n machdep.cpu.features machdep.cpu.leaf7_features)"
for feature in AVX2 FMA F16C; do
    if ! [[ " $features " =~ [[:space:]]${feature}(,|[[:space:]]) ]]; then
        echo "The CPU must expose $feature." >&2
        exit 2
    fi
done
if [[ "$(/usr/sbin/sysctl -n hw.memsize)" -lt 17179869184 ]]; then
    echo "This profile requires 16 GiB of RAM." >&2
    exit 2
fi
umask 077
ulimit -c 0
state="$root/.capswriter-macos"
mkdir -p "$state"/{tmp,cache,logs}
export TMPDIR="$state/tmp" TMP="$state/tmp" TEMP="$state/tmp" XDG_CACHE_HOME="$state/cache"
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
unset PYTHONPATH PYTHONHOME DYLD_LIBRARY_PATH DYLD_FALLBACK_LIBRARY_PATH DYLD_INSERT_LIBRARIES
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
action="${1:-}"
case "$action" in
    setup) shift; /bin/bash scripts/macos-intel-build.sh "$@" ;;
    model|devices|serve|verify)
        if [[ ! -x "$state/venv/bin/python" ]]; then
            echo "Run scripts/macos-intel.sh setup first." >&2
            exit 2
        fi
        exec "$state/venv/bin/python" -B -s -m fork_server.native_macos_cli "$@"
        ;;
    *)
        echo "Usage: /bin/bash scripts/macos-intel.sh {setup|model|devices|serve|verify} ..." >&2
        exit 2
        ;;
esac
