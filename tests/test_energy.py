"""Energy behaviour, which is the reason the library exists.

A non-symplectic method of the same order would pass every convergence test
in `test_convergence.py` and fail everything here.
"""

import numpy as np
import pytest

from helpers import (
    NONSEP,
    NONSEP_P0,
    NONSEP_Q0,
    SHO,
    SHO_P0,
    SHO_Q0,
    energy_band,
    observed_order,
)
from symplecta import solve_symplectic_ivp as solve
from symplecta.methods import METHODS

EXPLICIT = ["symplectic_euler", "verlet", "yoshida4", "yoshida6", "yoshida8"]
# the band reaches round-off at the order the method converges at, so the
# high-order ones need their own grids to be measured on
BAND_STEPS = {
    1: (0.08, 0.04, 0.02),
    2: (0.08, 0.04, 0.02),
    4: (0.08, 0.04, 0.02),
    6: (0.4, 0.2, 0.1),
    8: (0.125, 0.1, 0.08),
}


@pytest.mark.parametrize("name", EXPLICIT)
def test_energy_stays_bounded_over_a_long_run(name):
    """Small, as opposed to bounded, which is the test below.

    Explicit Euler on this problem multiplies energy by (1 + h^2) every
    step, so it would fail by an enormous margin rather than marginally.
    """
    r = solve((0.0, 400.0), SHO_Q0, SHO_P0, method=name, h=0.02, **SHO)
    assert energy_band(r) < 0.05 * r.energy[0]


@pytest.mark.parametrize("name", EXPLICIT)
def test_the_band_does_not_grow_with_run_length(name):
    """The property the library exists for, and the easiest to fake a test for.

    Comparing the first and last energy of one run proves nothing, since every
    finite sequence sits inside its own range. A drifting method widens its
    band in proportion to the time integrated, so the way to catch it is to
    integrate for longer and watch whether the band follows.

    h is deliberately coarse. At a fine step the two highest-order methods sit
    on the round-off floor, where the band does creep up with run length.
    """
    short = energy_band(
        solve((0.0, 400.0), SHO_Q0, SHO_P0, method=name, h=0.1, **SHO)
    )
    longer = energy_band(
        solve((0.0, 1600.0), SHO_Q0, SHO_P0, method=name, h=0.1, **SHO)
    )
    assert longer < 1.5 * short


@pytest.mark.parametrize("name", EXPLICIT)
def test_energy_band_shrinks_at_the_method_order(name):
    order = METHODS[name].order
    hs = BAND_STEPS[order]
    bands = [
        energy_band(solve((0.0, 60.0), SHO_Q0, SHO_P0, method=name, h=h, **SHO))
        for h in hs
    ]
    assert observed_order(hs, bands) == pytest.approx(order, abs=0.3)


def test_higher_order_methods_conserve_energy_better():
    # coarse enough that even yoshida8 is still above round-off here
    kw = dict(h=0.1, **SHO)
    bands = {
        name: energy_band(solve((0.0, 60.0), SHO_Q0, SHO_P0, method=name, **kw))
        for name in EXPLICIT
    }
    assert bands["verlet"] < bands["symplectic_euler"] / 10
    assert bands["yoshida4"] < bands["verlet"] / 10
    assert bands["yoshida6"] < bands["yoshida4"] / 10
    assert bands["yoshida8"] < bands["yoshida6"] / 10


def test_implicit_midpoint_conserves_a_quadratic_invariant_exactly():
    """H = (p^2 + q^2)/2 is quadratic, and Gauss methods preserve those.

    The distinction from Verlet is qualitative, not a matter of degree:
    Verlet oscillates within an O(h^2) band, this should be flat to
    round-off.
    """
    h = 0.05
    r = solve(
        (0.0, 500.0), SHO_Q0, SHO_P0, method="implicit_midpoint", h=h,
        dHdq=lambda t, q, p: q,
        dHdp=lambda t, q, p: p,
        hamiltonian=lambda t, q, p: 0.5 * (p @ p + q @ q),
    )
    assert r.success
    assert energy_band(r) < 1e-9

    verlet = solve((0.0, 500.0), SHO_Q0, SHO_P0, method="verlet", h=h, **SHO)
    assert energy_band(r) < energy_band(verlet) / 1000


def test_energy_is_none_unless_asked_for():
    without = solve((0.0, 1.0), SHO_Q0, SHO_P0, h=0.01,
                    force=SHO["force"])
    assert without.energy is None

    with_it = solve((0.0, 1.0), SHO_Q0, SHO_P0, h=0.01, **SHO)
    assert with_it.energy is not None
    assert with_it.energy.shape == with_it.t.shape


def test_non_separable_energy_is_bounded():
    """Bounded means it does not grow with the time integrated.

    Comparing the first and last energy of one run cannot show that, since
    any finite sequence lies inside its own range.
    """
    r = solve((0.0, 200.0), NONSEP_Q0, NONSEP_P0, method="implicit_midpoint",
              h=0.01, **NONSEP)
    assert r.success
    assert energy_band(r) < 1e-4

    short, longer = (
        energy_band(solve((0.0, tf), NONSEP_Q0, NONSEP_P0,
                          method="implicit_midpoint", h=0.02, **NONSEP))
        for tf in (100.0, 400.0)
    )
    assert longer < 1.5 * short


def test_finite_difference_gradients_match_exact_ones():
    """The convenience path must be a drop-in, not a degraded mode."""
    common = {"method": "implicit_midpoint", "h": 0.01, "tol": 1e-10}
    exact = solve((0.0, 50.0), NONSEP_Q0, NONSEP_P0, **common, **NONSEP)
    approx = solve((0.0, 50.0), NONSEP_Q0, NONSEP_P0, **common,
                   hamiltonian=NONSEP["hamiltonian"])
    assert np.allclose(exact.q, approx.q, atol=1e-8)
    assert np.allclose(exact.p, approx.p, atol=1e-8)
