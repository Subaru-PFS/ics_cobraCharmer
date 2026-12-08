#!/bin/bash
# ./chain.sh <config.yaml> <stage> [<stage> ...]
# Runs stages in order with recipe.sh, stopping at the first failure.  A stage is a script name of
# stages/ without .py, with its arguments after a colon: s03_rebuild:base.  Each stage's output goes
# to <dataRoot>/logs/<run name>/<stage>_<UTC time>.log.
set -e
config=$(readlink -f "$1"); shift
here=$(dirname "$(readlink -f "$0")")
dataRoot=$(awk '/^dataRoot:/ {print $2}' "$config")
run=$(awk '/^run:/ {inRun=1; next} /^[^ #]/ {inRun=0} inRun && /^  name:/ {print $2}' "$config")
logs=$dataRoot/logs/$run
mkdir -p "$logs"
for item in "$@"; do
    stage=${item%%:*}
    args=()
    [[ $item == *:* ]] && IFS=, read -r -a args <<< "${item#*:}"
    log=$logs/${item//[:,]/_}_$(date -u +%Y%m%dT%H%M%S).log
    echo "$(date -u +%FT%T) $item -> $log"
    if ! "$here/recipe.sh" "$config" "$here/stages/$stage.py" "${args[@]}" > "$log" 2>&1; then
        echo "$(date -u +%FT%T) $item FAILED, see $log"
        exit 1
    fi
    grep -h '^wrote' "$log" | tail -1
done
echo "$(date -u +%FT%T) done"
