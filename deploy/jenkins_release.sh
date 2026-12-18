#!/usr/bin/env bash
set -euo pipefail

directory=$1
image=$2
mode=$3
port=$4
cd -- "$directory"

files=(-f deploy/compose.yaml)
case "$mode" in
    local) ;;
    r2) files+=(-f deploy/compose.r2.yaml) ;;
    tunnel) files+=(-f deploy/compose.tunnel.yaml) ;;
    r2-tunnel) files+=(-f deploy/compose.r2.yaml -f deploy/compose.tunnel.yaml) ;;
    *) exit 2 ;;
esac
env_files=(--env-file .env)
if [[ -f .env.image ]]; then
    env_files+=(--env-file .env.image)
fi

stack() { docker compose "${env_files[@]}" "${files[@]}" "$@"; }

check_health() {
    for ((attempt = 0; attempt < 30; attempt++)); do
        if curl -fsS --max-time 4 "http://127.0.0.1:$port/healthz"; then
            return
        fi
        sleep 2
    done
    return 1
}

previous_id=$(stack ps -q api)
previous=
if [[ -n "$previous_id" ]]; then
    previous=$(docker inspect --format '{{.Config.Image}}' "$previous_id")
fi

file=$(mktemp .env.image.XXXXXX)
trap 'rm -f -- "$file"' EXIT
printf 'TELCO_IMAGE=%s\n' "$image" > "$file"
export TELCO_IMAGE="$image"
if ! stack up -d --no-build --no-deps api worker || ! check_health || ! mv -- "$file" .env.image; then
    if [[ -n "$previous" ]]; then
        export TELCO_IMAGE="$previous"
        stack up -d --no-build --no-deps api worker
        check_health
    fi
    exit 1
fi
docker inspect --format '{{.Config.Image}} {{.Image}}' "$(stack ps -q api)"
