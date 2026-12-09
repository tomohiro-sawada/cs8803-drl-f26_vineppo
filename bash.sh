#! /usr/bin/bash
# Source this file when working on this project
# so that I can use short cuts.


# envvars
export WORKDIR=$(pwd)
export TRASH="$WORKDIR/.trash"

# rip: rm alternative
# https://github.com/nivekuil/rip
export GRAVEYARD=$WORKDIR/.trash/

# flatten repo for LLM context
flatten_repo() {
    # Help
    if [[ "${1:-}" == "-h" ]]; then
        echo "WARNING: if you are sending the function output to a file, make sure it is written OUTSIDE the repo (e.g. to ../out.txt) to prevent INFINITE LOOPS."
        return 0
    fi
  fd --type f --size -1m --print0 |
    xargs -0 -I {} sh -c '
      printf "\n--- %s ---\n" "$1"
      cat -- "$1"
      printf "\n"
    ' sh {}

}


# Export all non-internal history metric keys across a project's runs.
wandb_metric_keys() {
  if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    echo "Usage: wandb_metric_keys [ENTITY [PROJECT]] > wandb-metric-keys.txt"
    echo "Defaults: tsawada/vineppo; WANDB_BASE_URL=https://api.forge.coreweave.com"
    return 0
  fi
  if (( $# > 2 )); then
    echo "Usage: wandb_metric_keys [ENTITY [PROJECT]]" >&2
    return 2
  fi
  WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.forge.coreweave.com}" \
    uv run python - "${1:-tsawada}" "${2:-vineppo}" <<'PY'
import json
import os
import sys

import requests
import wandb

entity, project_name = sys.argv[1:]
query = """
query MetricKeys($entity: String!, $project: String!, $cursor: String) {
  project(entityName: $entity, name: $project) {
    runs(first: 50, after: $cursor) {
      edges { node { historyKeys } }
      pageInfo { hasNextPage endCursor }
    }
  }
}
"""

api = wandb.Api()
url = os.environ["WANDB_BASE_URL"].rstrip("/") + "/graphql"
keys = set()
cursor = None

while True:
    response = requests.post(
        url, auth=("api", api.api_key),
        json={"query": query, "variables": {
            "entity": entity, "project": project_name, "cursor": cursor,
        }},
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("errors"):
        raise SystemExit(payload["errors"])
    project = payload["data"]["project"]
    if project is None:
        raise SystemExit(f"Project {entity}/{project_name} is inaccessible")
    page = project["runs"]
    for edge in page["edges"]:
        metadata = edge["node"]["historyKeys"]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        keys.update(k for k in (metadata or {}).get("keys", []) if not k.startswith("_"))
    if not page["pageInfo"]["hasNextPage"]:
        break
    next_cursor = page["pageInfo"]["endCursor"]
    assert next_cursor and next_cursor != cursor, "Pagination cursor did not advance"
    cursor = next_cursor

if not keys:
    raise SystemExit("No logged metric keys found")
print("\n".join(sorted(keys)))
print(f"{len(keys)} metric keys exported", file=sys.stderr)
PY
}

# timestamp: current time in a compact, sortable format
timestamp() {
  local format='%Y%m%d-%H%M%S'
  date "+$format"
}
