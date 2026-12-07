#!/bin/bash
# Run a sweep file on the laptop: the points sweep_hyperparams.sh generates, trained
# in parallel on the CPU, then tested one at a time on Metal. No SLURM.
#
#   bash misc/run_sweep_local.sh sweeps/<sweep>.toml               train, then test
#   bash misc/run_sweep_local.sh sweeps/<sweep>.toml --jobs 8      8 trainings at once
#   bash misc/run_sweep_local.sh sweeps/<sweep>.toml --test-only   models already trained
#   bash misc/run_sweep_local.sh sweeps/<sweep>.toml --train-only
#   bash misc/run_sweep_local.sh sweeps/<sweep>.toml --dry-run     generate, run nothing
#   --gpu-memory 6G                                               GPU_MEMORY for the tests
#
# Run from expts/. The sweep file should say cluster = "laptop" and one array task per
# job (see sweeps/p0p0007_sig0p007_local.toml). Training needs GNU parallel; each
# training is one julia process (~2-2.5 GB of RAM at a 10^6-shot training file), so
# --jobs is bounded by memory as much as by cores. Testing reads the whole 10^6-shot
# test file and runs on Metal, one point at a time, with its output on the terminal.
set -euo pipefail

SWEEP_FILE=""
JOBS=4
GPU_MEMORY_SETTING="6G"
DO_TRAIN=1
DO_TEST=1
DRY_RUN=0
while [ $# -gt 0 ]; do
    case "$1" in
        --jobs)         JOBS="${2:-}"; shift ;;
        --jobs=*)       JOBS="${1#*=}" ;;
        --gpu-memory)   GPU_MEMORY_SETTING="${2:-}"; shift ;;
        --gpu-memory=*) GPU_MEMORY_SETTING="${1#*=}" ;;
        --train-only)   DO_TEST=0 ;;
        --test-only)    DO_TRAIN=0 ;;
        --dry-run)      DRY_RUN=1 ;;
        --help|-h)      awk 'NR==1 {next} /^#/ {print; next} {exit}' "$0"; exit 0 ;;
        -*)             echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
        *)              SWEEP_FILE="$1" ;;
    esac
    shift
done
if [ -z "$SWEEP_FILE" ]; then
    echo "usage: bash misc/run_sweep_local.sh sweeps/<sweep>.toml [options] (see --help)" >&2
    exit 2
fi
if [ "$DO_TRAIN" -eq 0 ] && [ "$DO_TEST" -eq 0 ]; then
    echo "--train-only and --test-only together run nothing" >&2
    exit 2
fi
case "$JOBS" in
    ''|*[!0-9]*|0) echo "--jobs must be a positive integer (got '$JOBS')" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
EXPTS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$EXPTS_DIR"
if [ ! -f "$SWEEP_FILE" ]; then
    echo "no sweep file $SWEEP_FILE (paths are relative to expts/)" >&2
    exit 2
fi
sweep_string() {   # <key>: the quoted value of a "key = ..." line of the sweep file
    grep -E "^[[:space:]]*$1[[:space:]]*=" "$SWEEP_FILE" | head -1 | sed -E 's/^[^=]*=[[:space:]]*"([^"]*)".*/\1/'
}
WORKDIR="$(sweep_string workdir)"
CODENAME="$(sweep_string codename)"
DATA="$WORKDIR/$CODENAME"
if [ "$(sweep_string cluster)" != "laptop" ]; then
    echo "$SWEEP_FILE does not say cluster = \"laptop\"; this script runs laptop sweeps only." >&2
    exit 2
fi
if [ "$DO_TRAIN" -eq 1 ] && [ "$DRY_RUN" -eq 0 ] && ! command -v parallel >/dev/null 2>&1; then
    echo "training needs GNU parallel (brew install parallel)" >&2
    exit 1
fi

# ------------------------------------------------------------- generation ---
# All point TOMLs, commands and checks come from the generator. A refused sweep
# writes nothing, so stop there.
GENERATOR_LOG="$(mktemp)"
if ! bash sweep_hyperparams.sh "$SWEEP_FILE" > "$GENERATOR_LOG"; then
    cat "$GENERATOR_LOG"
    rm -f "$GENERATOR_LOG"
    echo "[run_sweep_local] sweep_hyperparams.sh refused the sweep (see above); nothing was run." >&2
    exit 1
fi
TS="$(grep -o 'hp_sweep_train_[0-9_-]*\.txt' "$GENERATOR_LOG" | head -1 | sed -E 's/hp_sweep_train_(.*)\.txt/\1/')"
sed -n '/training point/,/^  optimizer/p' "$GENERATOR_LOG"
rm -f "$GENERATOR_LOG"
if [ -z "$TS" ]; then
    echo "[run_sweep_local] could not find the generated command lists in the generator's report" >&2
    exit 1
fi

# The jobs stage the run directory to $WORKDIR_RUNTIME; here the data never moves.
TRAIN_LIST="$DATA/cluster/local_train_${TS}.txt"
TEST_LIST="$DATA/cluster/local_test_${TS}.txt"
MODEL_LIST="$DATA/cluster/hp_sweep_models_${TS}.txt"
sed "s|\$WORKDIR_RUNTIME|$WORKDIR|g" "$DATA/cluster/hp_sweep_train_${TS}.txt" > "$TRAIN_LIST"
sed "s|\$WORKDIR_RUNTIME|$WORKDIR|g" "$DATA/cluster/hp_sweep_test_${TS}.txt" > "$TEST_LIST"
N_TRAIN=$(wc -l < "$TRAIN_LIST" | tr -d ' ')
N_TEST=$(wc -l < "$TEST_LIST" | tr -d ' ')
echo
echo "[run_sweep_local] $N_TRAIN training point(s) -> $TRAIN_LIST"
echo "                  $N_TEST test point(s)     -> $TEST_LIST"
if [ "$DRY_RUN" -eq 1 ]; then
    echo "  first training command: $(head -1 "$TRAIN_LIST")"
    echo "  first test command:     $(head -1 "$TEST_LIST")"
    echo "[run_sweep_local] --dry-run: nothing was run."
    exit 0
fi

# --------------------------------------------------------------- training ---
if [ "$DO_TRAIN" -eq 1 ]; then
    TRAIN_JOBLOG="$DATA/cluster/local_train_${TS}.joblog"
    echo
    echo "[run_sweep_local] training: $N_TRAIN point(s), $JOBS at a time, CPU; started $(date)"
    echo "  each point's output -> $DATA/cluster/local_train_${TS}/"
    PARALLEL_STATUS=0
    USE_GPU=0 JULIA_NUM_THREADS=1 parallel --jobs "$JOBS" --joblog "$TRAIN_JOBLOG" \
        --results "$DATA/cluster/local_train_${TS}" < "$TRAIN_LIST" &
    wait "$!" || PARALLEL_STATUS=$?
    N_OK=$(awk 'NR>1 && $7 == 0' "$TRAIN_JOBLOG" | wc -l | tr -d ' ')
    echo "  finished $(date): $N_OK/$N_TRAIN point(s) exited 0"
    if [ "$N_OK" -ne "$N_TRAIN" ] || [ "$PARALLEL_STATUS" -ne 0 ]; then
        awk -F'\t' 'NR>1 && $7 != 0 {print "    FAILED (exit " $7 "): " $9}' "$TRAIN_JOBLOG"
        echo "  training did not complete; not testing a partial model set." >&2
        exit 1
    fi
fi
if [ "$DO_TEST" -eq 0 ]; then
    exit 0
fi

# ---------------------------------------------------------------- testing ---
# The generator writes retrain = true (training needs it); a test left that way
# trains a model of its own. Flip it in this sweep's TOMLs only.
for toml in $(sed -E 's/.*--hyperparams ([^ ]+).*/\1/' "$TEST_LIST" | sort -u); do
    sed -E 's|^([[:space:]]*retrain[[:space:]]*=[[:space:]]*)true|\1false|' "$DATA/models/$toml" > "$DATA/models/$toml.tmp"
    mv "$DATA/models/$toml.tmp" "$DATA/models/$toml"
done
# Every model by name: a missing weights file would make its test TRAIN one.
N_MISSING=0
while IFS= read -r model; do
    if [ ! -f "$DATA/models/$model" ]; then
        echo "  model missing: $model" >&2
        N_MISSING=$((N_MISSING + 1))
    fi
done < "$MODEL_LIST"
if [ "$N_MISSING" -ne 0 ]; then
    echo "[run_sweep_local] $N_MISSING model(s) missing; not testing a partial model set." >&2
    exit 1
fi
# neural_bp_experiments.jl skips a test whose results file exists and reports the old
# numbers, so this sweep's earlier results go first.
N_STALE=0
while IFS= read -r cmd; do
    toml="$(printf '%s' "$cmd" | sed -E 's/.*--hyperparams ([^ ]+).*/\1/')"
    run_tag="$(sed -nE 's/^[[:space:]]*run_tag[[:space:]]*=[[:space:]]*"([^"]*)".*/\1/p' "$DATA/models/$toml" | head -1)"
    seed="$(printf '%s' "$cmd" | sed -nE 's/.*--seed ([0-9]+).*/\1/p')"
    if [ -z "$seed" ]; then
        seed="$(sed -nE 's/^[[:space:]]*seed[[:space:]]*=[[:space:]]*([0-9]+).*/\1/p' "$DATA/models/$toml" | head -1)"
    fi
    test_stem="$(printf '%s' "$cmd" | sed -E 's/.*--test ([^ ]+)\.txt.*/\1/')"
    train_stem="$(printf '%s' "$cmd" | sed -E 's/.*--train ([^ ]+)\.txt.*/\1/')"
    for stale in "$DATA"/results/simulation_results_"${test_stem}"_*trained_using_"${train_stem}"*"${run_tag}"_seed_"${seed}".csv; do
        if [ -f "$stale" ]; then
            rm -f "$stale"
            N_STALE=$((N_STALE + 1))
        fi
    done
done < "$TEST_LIST"

TEST_LOG="$DATA/cluster/local_test_${TS}.log"
printf '# point\texit\tseconds\tcommand\n' > "$TEST_LOG"
echo
echo "[run_sweep_local] testing: $N_TEST point(s), one at a time on Metal (GPU_MEMORY=$GPU_MEMORY_SETTING);"
echo "  removed $N_STALE earlier result(s) of these points; started $(date)"
POINT=0
N_OK=0
START_ALL=$(date +%s)
# The list is read on fd 3: a command that reads stdin cannot swallow the rest.
while IFS= read -r cmd <&3; do
    POINT=$((POINT + 1))
    toml="$(printf '%s' "$cmd" | sed -E 's/.*--hyperparams ([^ ]+).*/\1/')"
    echo
    echo "----- [$POINT/$N_TEST] $toml"
    T0=$(date +%s)
    RC=0
    USE_GPU=1 GPU_MEMORY="$GPU_MEMORY_SETTING" JULIA_NUM_THREADS=1 bash -c "$cmd" || RC=$?
    T1=$(date +%s)
    if [ "$RC" -eq 0 ]; then
        N_OK=$((N_OK + 1))
    else
        echo "      FAILED (exit $RC)"
    fi
    ELAPSED=$((T1 - START_ALL))
    REMAINING=$((ELAPSED * (N_TEST - POINT) / POINT))
    printf '      %ds   |   elapsed %dh%02dm, ~%dh%02dm left\n' $((T1 - T0)) \
        $((ELAPSED / 3600)) $(((ELAPSED % 3600) / 60)) $((REMAINING / 3600)) $(((REMAINING % 3600) / 60))
    printf '%s\t%s\t%s\t%s\n' "$POINT" "$RC" "$((T1 - T0))" "$cmd" >> "$TEST_LOG"
done 3< "$TEST_LIST"
echo
echo "[run_sweep_local] finished $(date): $N_OK/$N_TEST test(s) exited 0; log -> $TEST_LOG"
if [ "$N_OK" -ne "$N_TEST" ]; then
    exit 1
fi
