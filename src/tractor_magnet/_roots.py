"""Scalar root refinement for the stability calculations."""

from collections.abc import Callable

from scipy.optimize import bisect, brentq


def refine_root(
    function: Callable[[float], float], left: float, right: float, *, xtol: float
) -> float:
    """Solve a sign-changing bracket, retrying by bisection if Brent's method stalls."""

    root, result = brentq(function, left, right, xtol=xtol, full_output=True, disp=False)
    if result.converged:
        return float(root)
    return float(bisect(function, left, right, xtol=xtol))
