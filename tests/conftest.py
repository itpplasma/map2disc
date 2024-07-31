import pytest

from map2disc.zernike import SymbolicZernikePolynomial


@pytest.fixture(autouse=True)
def disable_cache(tmp_path):
    """
    Disable Symbolic-Zernike-Polynomial caching.

    Setting the cache path to a temporary directory results in a ~10x speedup of the whole test suite.
    Saving and loading the cache during ContainerZernikeBase takes up to 10s.
    """
    SymbolicZernikePolynomial.cache_enabled = False
    SymbolicZernikePolynomial.cache_path = tmp_path / SymbolicZernikePolynomial.cache_path.name
