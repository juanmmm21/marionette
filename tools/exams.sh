#!/usr/bin/env bash
# Examina a los robots de policies/ con 500 pruebas que no han visto y lo escribe en docs/robots.md.
set -euo pipefail
cd "$(dirname "$0")/.."
# Los decimales, con punto en cualquier máquina.
export LC_ALL=C
cargo build --release --quiet -p marionette
exams=500
tasks=(walk hop reach pick)
varieties=(1 1.5 1.9)

sheets=$(mktemp -d)
trap 'rm -rf "$sheets"' EXIT
# Cada examen usa un solo hilo: van todos a la vez.
running=()
for task in "${tasks[@]}"; do
    for variety in "${varieties[@]}"; do
        target/release/marionette eval "policies/$task.json" --episodes $exams --seed 77 --variety "$variety" \
            >"$sheets/$task-$variety" &
        running+=($!)
    done
done
for one in "${running[@]}"; do wait "$one"; done

{
    echo "# What the robots can do"
    echo
    echo "Written by \`tools/exams.sh\`. Do not edit by hand."
    echo
    echo "Each robot in \`policies/\` takes $exams exams it has never seen, in simulators as varied as those of its"
    echo "training, and then 1.5 and 1.9 times as varied. Masses, motor strength, stiffness, friction and load change"
    echo "from one exam to the next."
    echo
    echo "| Task | Usual variety | 1.5 times | 1.9 times | Energy out of nowhere | Work per exam | Overlap | Over the motor limit |"
    echo "| --- | --- | --- | --- | --- | --- | --- | --- |"
    for task in "${tasks[@]}"; do
        row="| $task"
        for variety in "${varieties[@]}"; do
            row+=" | $(awk '/^solved/ {split($2, n, "/"); printf "%.1f %%", 100 * n[1] / n[2]}' "$sheets/$task-$variety")"
        done
        row+=" | $(awk '/out of nowhere/ {printf "%s J | %s J", $2, $10}' "$sheets/$task-1")"
        row+=" | $(awk '/of overlap/ {printf "%s mm | %s N m", $1, $5}' "$sheets/$task-1")"
        echo "$row |"
    done
    echo
    echo "The last four columns are the worst that the auditor of ADR 0020 saw in the exams of usual variety. For the"
    echo "arm that picks a cube, the last one is a force of its fingers, in newtons, out of the 8 N they can give. ADR 0022"
    echo "measures where that and the overlap come from, and that the arm does as well without them."
} >"$sheets/robots.md"
mv "$sheets/robots.md" docs/robots.md
