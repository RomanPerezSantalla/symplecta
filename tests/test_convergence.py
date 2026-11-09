"""Every method should converge at its advertised order.

`order` is a class attribute, so the expected slope comes from the method
itself rather than being restated here.
"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from helpers import (
    DRIVEN,
    GRAV,
    NONSEP,
    NONSEP_P0,
    NONSEP_Q0,
    PENDULUM,
    PENDULUM_ANGLE,
    ROD,
    SHO,
    SHO_P0,
    SHO_Q0,
    angle_state,
    angle_to_cartesian,
    driven_exact,
    observed_order,
    pendulum_state,
    sho_exact,
)
from symplecta import solve_symplectic_ivp as solve
from symplecta.methods import METHODS

EXPLICIT = ["symplectic_euler", "verlet", "yoshida4", "yoshida6"]
# high-order methods reach round-off sooner, so they get coarser grids. Every
# step divides its interval exactly, so the run uses the h asked for rather
# than the reduced one the driver would otherwise pick.
STEPS = {
    1: (0.02, 0.01, 0.005),
    2: (0.02, 0.01, 0.005),
    4: (0.1, 0.05, 0.025),
    6: (0.5, 0.25, 0.125),
}


def _final_error(method, problem, q0, p0, tf, h, exact, **kw):
    r = solve((0.0, tf), q0, p0, method=method, h=h, **problem, **kw)
    assert r.success
    return float(np.linalg.norm(r.q[:, -1] - exact))


@pytest.mark.parametrize("name", EXPLICIT)
def test_explicit_methods_converge_at_their_order(name):
    order = METHODS[name].order
    hs = STEPS[order]
    exact, _ = sho_exact(1.0)
    errors = [
        _final_error(name, SHO, SHO_Q0, SHO_P0, 1.0, h, exact) for h in hs
    ]
    assert observed_order(hs, errors) == pytest.approx(order, abs=0.25)


@pytest.mark.parametrize("name", ["verlet", "yoshida4", "yoshida6"])
def test_order_survives_a_time_dependent_force(name):
    """Regression: force evaluated at the wrong time within a step.

    Verlet's second kick belongs at t + h and Yoshida's three kicks at their
    accumulated substep times. Getting either wrong is invisible on an
    autonomous problem and drops the method to first order here.
    """
    order = METHODS[name].order
    hs = STEPS[order]
    errors = [
        _final_error(name, DRIVEN, SHO_Q0, SHO_P0, 5.0, h, driven_exact(5.0))
        for h in hs
    ]
    assert observed_order(hs, errors) == pytest.approx(order, abs=0.25)


def test_yoshida8_is_accurate_even_though_its_rate_is_not_measurable():
    """Yoshida 8 has no clean order window on this problem in float64.

    Between an h coarse enough for the h^8 term to dominate the h^10 one and
    an h fine enough to still sit above round-off there is almost nothing
    left, and the fitted slope lands anywhere between 6 and 9. The order is
    measured on the energy band instead, in test_energy.py; what is checked
    here is that the method is doing what an eighth-order one should.
    """
    exact, _ = sho_exact(1.0)
    eight = _final_error("yoshida8", SHO, SHO_Q0, SHO_P0, 1.0, 0.25, exact)
    six = _final_error("yoshida6", SHO, SHO_Q0, SHO_P0, 1.0, 0.25, exact)
    assert eight < six / 100

    # same time-placement regression as above, as a threshold rather than a
    # slope: freezing t inside the step leaves an error of 9e-3 here
    driven = _final_error("yoshida8", DRIVEN, SHO_Q0, SHO_P0, 5.0, 0.125,
                          driven_exact(5.0))
    assert driven < 1e-9

def test_implicit_midpoint_converges_at_second_order():
    hs = (0.04, 0.02, 0.01)
    reference = solve(
        (0.0, 2.0), NONSEP_Q0, NONSEP_P0, method="implicit_midpoint",
        h=1e-4, **NONSEP,
    )
    errors = [
        _final_error(
            "implicit_midpoint", NONSEP, NONSEP_Q0, NONSEP_P0, 2.0, h,
            reference.q[:, -1],
        )
        for h in hs
    ]
    assert observed_order(hs, errors) == pytest.approx(2, abs=0.25)


@pytest.mark.parametrize("name", ["shake", "rattle", "rattle4"])
def test_constrained_methods_converge_against_independent_physics(name):
    """Reference is the angle formulation, not a finer run of the same method.

    A constrained method that is wrong but self-consistent would still show
    a clean slope against itself; it cannot also agree with a completely
    different parameterisation of the same pendulum.
    """
    tf = 2.0
    th0, pth0 = angle_state()
    fine = solve((0.0, tf), th0, pth0, method="yoshida4", h=1e-4,
                 **PENDULUM_ANGLE)
    exact, _ = angle_to_cartesian(fine.q[:, -1], fine.p[:, -1])

    q0, p0 = pendulum_state()
    hs = (0.02, 0.01, 0.005)
    errors = [
        _final_error(name, PENDULUM, q0, p0, tf, h, exact, tol=1e-12)
        for h in hs
    ]
    assert observed_order(hs, errors) == pytest.approx(
        METHODS[name].order, abs=0.25)


def _nonsep_reference(tf, drive):
    """The non-separable problem, solved very tightly by an unrelated method."""
    def rhs(t, y):
        return [y[1] * (1 + y[0] ** 2),
                -(y[1] ** 2 * y[0] + y[0] - drive(t))]

    return solve_ivp(rhs, (0.0, tf), [NONSEP_Q0[0], NONSEP_P0[0]],
                     method="DOP853", rtol=1e-13, atol=1e-14).y[0, -1]


def test_implicit_midpoint4_converges_at_fourth_order():
    """DOP853 as the reference, since a fine implicit midpoint run is only good
    to about 1e-9 here, the same size as the errors being measured.
    """
    exact = np.array([_nonsep_reference(2.0, lambda t: 0.0)])
    hs = (0.1, 0.05, 0.025)
    errors = [
        _final_error("implicit_midpoint4", NONSEP, NONSEP_Q0, NONSEP_P0, 2.0,
                     h, exact, tol=1e-13)
        for h in hs
    ]
    assert observed_order(hs, errors) == pytest.approx(4, abs=0.25)


# Only Verlet and Yoshida had a time-dependent test, and that is how a force
# evaluated at the wrong time was caught. These cover the rest.
DRIVE_A, DRIVE_OMEGA = 3.0, 2.7


def _drive(t):
    return DRIVE_A * np.cos(DRIVE_OMEGA * t)


@pytest.mark.parametrize("name", ["rattle", "rattle4"])
def test_constrained_order_survives_a_time_dependent_force(name):
    """Reference is the angle formulation again, where the drive is a torque."""
    tf = 2.0

    def torque(t, th):
        return np.array([ROD * (_drive(t) * np.cos(th[0])
                                - GRAV * np.sin(th[0]))])

    th0, pth0 = angle_state()
    fine = solve((0.0, tf), th0, pth0, method="yoshida6", h=1e-3,
                 force=torque, mass=ROD**2)
    q_exact, p_exact = angle_to_cartesian(fine.q[:, -1], fine.p[:, -1])

    def force(t, q):
        return np.array([_drive(t), -GRAV])

    q0, p0 = pendulum_state()
    hs = (0.04, 0.02, 0.01)
    eq, ep = [], []
    for h in hs:
        r = solve((0.0, tf), q0, p0, method=name, h=h, tol=1e-13,
                  force=force, constraints=PENDULUM["constraints"])
        assert r.success
        eq.append(np.linalg.norm(r.q[:, -1] - q_exact))
        ep.append(np.linalg.norm(r.p[:, -1] - p_exact))
    order = METHODS[name].order
    assert observed_order(hs, eq) == pytest.approx(order, abs=0.25)
    assert observed_order(hs, ep) == pytest.approx(order, abs=0.25)


@pytest.mark.parametrize("name,hs", [
    ("implicit_midpoint", (0.025, 0.0125, 0.00625)),
    ("implicit_midpoint4", (0.1, 0.05, 0.025)),
])
def test_general_order_survives_a_time_dependent_hamiltonian(name, hs):
    """The second order grid is finer on purpose, with a drive this strong its
    slope is still around 1.2 and 1.9 at coarser steps.
    """
    def dHdq(t, q, p):
        return p**2 * q + q - _drive(t)

    exact = _nonsep_reference(2.0, _drive)
    errors = []
    for h in hs:
        r = solve((0.0, 2.0), NONSEP_Q0, NONSEP_P0, method=name, h=h,
                  tol=1e-13, dHdq=dHdq, dHdp=NONSEP["dHdp"])
        assert r.success
        errors.append(abs(r.q[0, -1] - exact))
    assert observed_order(hs, errors) == pytest.approx(
        METHODS[name].order, abs=0.25)


def test_every_method_in_the_registry_is_covered():
    """Fail loudly when a new method is added without a convergence test."""
    covered = set(EXPLICIT) | {"yoshida8", "implicit_midpoint",
                              "shake", "rattle", "rattle4",
                              "implicit_midpoint4"}
    assert covered == set(METHODS)
