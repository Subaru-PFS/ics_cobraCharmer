#!/bin/bash
# ./recipe.sh <config.yaml> <stage script> [args]   (the script gets: <config.yaml> [args])
# Runs a stage in the pipe2d stack (pfsa01), with the configured pfs_utils first on PYTHONPATH and
# PFS_INSTDATA_DIR set to the configured instdata.  One thread per process, niced.
set -e
config=$(readlink -f "$1"); shift
here=$(dirname "$(readlink -f "$0")")
python=$(readlink -f "$here/../../..")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0 MPLBACKEND=Agg
source /work/stack/loadLSST.bash >/dev/null 2>&1
conda deactivate >/dev/null 2>&1 || true
conda activate "$LSST_CONDA_ENV_NAME" >/dev/null 2>&1
setup pfs_pipe2d >/dev/null 2>&1
eval "$(PYTHONPATH=$python:$PYTHONPATH python -m ics.cobraCharmer.recalib.env "$config")"
script=$1; shift
exec nice -n 10 python -u "$script" "$config" "$@"
