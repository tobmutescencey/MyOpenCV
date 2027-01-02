#!/usr/bin/env bash
# Usage: bench_graph_linux.sh CPU current-build [baseline-build]
set -euo pipefail
cpu=${1:?supply a CPU number}
current=${2:?supply a build directory}
baseline=${3:-}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run() {
    local version=$1 dir=$2 round=$3
    shift 3
    echo "version=$version round=$round"
    taskset -c "$cpu" "$dir/tests/bench_graph_compare" "$@"
}
for workload in chain gradient; do
    args=()
    if [[ $workload == gradient ]]; then args+=(--gradient); fi
    echo "workload=$workload cpu=$cpu"
    for round in 1 2 3; do
        if [[ -n $baseline ]]; then run baseline "$baseline" "$round" "${args[@]}"; fi
        run current "$current" "$round" "${args[@]}"
    done
    for version in baseline current; do
        dir=$current
        if [[ $version == baseline ]]; then
            if [[ -z $baseline ]]; then continue; fi
            dir=$baseline
        fi
        echo "version=$version allocations"
        taskset -c "$cpu" "$dir/tests/bench_graph_allocations" "${args[@]}"
        for route in step frame stream opencv; do
            echo "version=$version isolated=$route"
            /usr/bin/time -f 'peak_rss_kib=%M' taskset -c "$cpu" \
                "$dir/tests/bench_graph_compare" "${args[@]}" --only "$route" 2>&1
        done
    done
done
