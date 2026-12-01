#!/bin/sh
# Opt-in real-weight test. Run from a Linux host with Docker and a local V3 image.
set -eu

if [ "$#" -ne 3 ] || [ ! -f "$2" ] || [ ! -r "$2" ] || [ -z "$3" ]; then
    echo 'Usage: sh smoke_musci.sh LOCAL_IMAGE SHORT_WAV EXPECTED_TEXT_FRAGMENT' >&2
    exit 2
fi
image=$1
audio=$2
expected=$3
docker image inspect "$image" >/dev/null

container=
volume=$(docker volume create)
cleanup() {
    if [ -n "$container" ]; then
        docker rm -fv "$container" >/dev/null
    fi
    docker volume rm "$volume" >/dev/null
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for network in bridge none; do
    echo "Starting Musci with network=$network and model volume $volume"
    container=$(docker create --pull=never --network "$network" \
        --cap-drop ALL --security-opt no-new-privileges \
        --mount "type=volume,source=$volume,target=/app/models" \
        -e CAPSWRITER_MODEL_TYPE=qwen_asr -e CAPSWRITER_QWEN_GGUF_SOURCE=musci-q4_k \
        -e CAPSWRITER_HTTP_API_ENABLE=true -e CAPSWRITER_HTTP_API_BIND=127.0.0.1 \
        -e CAPSWRITER_SERVER_ADDR=127.0.0.1 "$image")
    docker start "$container" >/dev/null
    deadline=$(( $(date +%s) + 1800 ))
    until docker exec "$container" python docker/server/healthcheck.py; do
        if [ "$(docker inspect -f '{{.State.Running}}' "$container")" != true ] ||
           [ "$(date +%s)" -ge "$deadline" ]; then
            docker logs --tail 50 "$container" >&2
            exit 1
        fi
        sleep 3
    done

    # Older images ignore the override. Check the entrypoint selected it.
    docker logs "$container" 2>&1 | grep -F 'Qwen full GGUF override uses the CrispASR CPU backend' >/dev/null
    docker exec -i "$container" sh -c 'cat > /tmp/capswriter-smoke.wav' < "$audio"
    docker exec "$container" python check_http_api.py \
        --audio /tmp/capswriter-smoke.wav --expect "$expected"
    docker rm -fv "$container" >/dev/null
    container=
done
