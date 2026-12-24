"""Bound small CPU math pools before NumPy/Torch initialize in worker processes."""
import os


def configure_cpu_threads(*,training=False):
    # Four account threads provide concurrency. Tiny policy matrix products do not
    # need one BLAS pool per logical CPU; those pools also reserve large stacks.
    defaults={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'2' if training else '1',
              'MKL_NUM_THREADS':'2' if training else '1','NUMEXPR_NUM_THREADS':'1'}
    for key,value in defaults.items():os.environ.setdefault(key,value)
    return {key:os.environ[key] for key in defaults}
