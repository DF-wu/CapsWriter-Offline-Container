#!/usr/bin/env bash
# From a v4 checkout containing the fix. Each invocation uses a fresh scratch volume.
set -euo pipefail
root=$(git rev-parse --show-toplevel)
rel=docs/reports/experiments/cohere-quant-20261218
work=$(mktemp -d)
echo "Scratch directory (retained for inspection): $work"
image=ghcr.io/df-wu/capswriter-offline-server@sha256:a261e0b9fe9db3e2de1b3aa8de1b1d1ee9d03c2386277743e29f397cf46e3cce
cd "$work"
python_cmd=(uv run --no-project --python 3.12 --with pyarrow==26.0.1 --with numpy==2.5.5
    --with soundfile==0.14.0 --with soxr==1.2.0 --with opencc-python-reimplemented==0.1.7 python)
"${python_cmd[@]}" "$root/$rel/fetch.py"
"${python_cmd[@]}" "$root/$rel/corpus.py"
for file in core/server/connection/ws_recv.py core/server/schema.py core/server/worker/pipeline.py; do
    mkdir -p "$(dirname "$file")"
    git -C "$root" show "b839b7c5703cd1f38a51708f88ff7b3929d2092e:$file" > "$file"
done

run_trial() {
    local backend=$1 script=$2 prefix=$3
    shift 3
    local flags=(--cpuset-cpus="${CPU_CORES:-24-29}")
    if [[ $backend == cuda ]]; then flags=(--gpus all --cpuset-cpus="${GPU_CORES:-0-5}"); fi
    if [[ $script == preview.py ]]; then
        mkdir "$prefix-models"
        flags+=(-v "$work/$prefix-models:/src/models" -e "REPLAY_PREFIX=$prefix")
        if [[ $prefix == ws ]]; then
            for f in core/server/connection/ws_recv.py core/server/schema.py core/server/worker/pipeline.py; do
                flags+=(-v "$work/$f:/src/$f:ro")
            done
        fi
    fi
    docker run --rm --network none --user "$(id -u):$(id -g)" "${flags[@]}" \
        -v "$work:/data" -v "$root:/src:ro" -w /data -e HOME=/tmp -e PYTHONPATH=/src \
        -e CAPSWRITER_LOG_DIR=/tmp -e PYTHONDONTWRITEBYTECODE=1 --entrypoint python \
        "$image" -u "/src/$rel/$script" "$backend" "$@"
}

run_trial cpu run.py - q6_k q8_0 q4_k
run_trial cpu run.py - --repeat q4_k q8_0 q6_k
run_trial cuda run.py - q8_0 q4_k q6_k
run_trial cuda run.py - --repeat q6_k q4_k q8_0
run_trial cuda preview.py ws q4_k q6_k q8_0
run_trial cuda preview.py fixed q4_k q6_k q8_0
run_trial cpu preview.py cpu-ws q4_k q6_k q8_0
PYTHONPATH="$root" "${python_cmd[@]}" "$root/$rel/score.py"
echo "Read $work/summary.json. Raw transcripts and audio stay in the scratch directory."
