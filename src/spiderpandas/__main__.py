"""``python -m spiderpandas`` warms the numba cache; see :func:`spiderpandas.warmup`."""

from spiderpandas import warmup

print(f"numba kernels cached in {warmup():.1f} s")
