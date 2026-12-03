# Source from a job script: node-local temp dir and JIT caches (numba, Triton,
# TorchInductor), removed when the job ends. Keeps them off the file-count
# limited /scratch/work quota that TMPDIR otherwise points to.
export TMPDIR="/tmp/${USER}.${SLURM_JOB_ID:-$$}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export NUMBA_CACHE_DIR="$TMPDIR/numba" TRITON_CACHE_DIR="$TMPDIR/triton" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
# Triton (torch.compile) builds a small C helper at first use; some GPU nodes have no
# system compiler, so load one from the module system there.
if ! command -v cc >/dev/null && ! command -v gcc >/dev/null; then
    type module >/dev/null 2>&1 || source /etc/profile.d/z00_lmod.sh
    module load triton/2025.1-gcc gcc/13.3.0
fi
export CC="${CC:-$(command -v gcc || command -v cc)}"
