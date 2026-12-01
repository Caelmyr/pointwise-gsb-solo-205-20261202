#!/usr/bin/env bash
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
port=${SNOWSECTION_WEB_PORT:-8428}
docker compose --project-directory "$project" -f "$project/compose.yaml" up -d --build --wait
printf 'SnowSection  http://127.0.0.1:%s/\n' "$port"
