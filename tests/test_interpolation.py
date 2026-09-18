"""t_eval must not quietly cost you what the method earned.

Interpolation used to be cubic regardless of method, which capped output at
fourth order, and energy was splined separately from the state it described.
"""

import numpy as np
import pytest

from helpers import PENDULUM, SHO, SHO_P0, SHO_Q0, observed_order, pendulum_state
from symplecta import ivp
from symplecta import solve_symplectic_ivp as solve

HS = (0.4, 0.2, 0.1, 0.05)


def _off_grid_error(method, h, tf=10.0):
    """Error at a point deliberately half a step off the grid."""
    probe = np.array([tf - h / 2])
    r = solve((0.0, tf), SHO_Q0, SHO_P0, method=method, h=h,
              t_eval=probe, **SHO)
    return abs(r.q[0, -1] - np.cos(probe[0]))


@pytest.mark.parametrize("name,expected", [
    ("verlet", 2), ("yoshida4", 4), ("yoshida6", 6), ("yoshida8", 8),
])
def test_t_eval_keeps_the_method_order(name, expected):
    """Regression: a fixed cubic spline capped every method at 4."""
    errors = [_off_grid_error(name, h) for h in HS]
    assert observed_order(HS, errors) == pytest.approx(expected, abs=0.4)


def test_energy_at_t_eval_matches_the_state_returned_beside_it():
    """Regression: energy was splined independently of q and p.

    The old behaviour reported an energy better than the state actually had,
    which hid interpolation error in the one quantity this library is for.
    """
    r = solve((0.0, 10.0), SHO_Q0, SHO_P0, method="yoshida6", h=0.1,
              t_eval=np.array([1.05, 2.35, 5.55]), **SHO)
    recomputed = 0.5 * r.p[0] ** 2 + 0.5 * r.q[0] ** 2
    assert np.allclose(r.energy, recomputed, rtol=0, atol=1e-15)


def test_t_eval_on_the_grid_reproduces_the_grid():
    grid = solve((0.0, 1.0), SHO_Q0, SHO_P0, method="verlet", h=0.01, **SHO)
    picked = grid.t[::10]
    r = solve((0.0, 1.0), SHO_Q0, SHO_P0, method="verlet", h=0.01,
              t_eval=picked, **SHO)
    assert np.allclose(r.q, grid.q[:, ::10], atol=1e-12)


def test_interpolated_points_leave_the_constraint_manifold():
    """Documents a known limitation rather than asserting it is absent.

    A spline through points on a circle does not stay on the circle, and no
    spline degree makes it exact. On-grid RATTLE holds g to solver tolerance;
    off-grid it does not, and this pins how much worse it gets.
    """
    q0, p0 = pendulum_state()
    g = PENDULUM["constraints"]["g"]

    grid = solve((0.0, 5.0), q0, p0, method="rattle", h=0.01, **PENDULUM)
    on = max(abs(g(grid.q[:, i])[0]) for i in range(grid.q.shape[1]))

    probe = np.linspace(0.005, 4.995, 200)
    off_r = solve((0.0, 5.0), q0, p0, method="rattle", h=0.01,
                  t_eval=probe, **PENDULUM)
    off = max(abs(g(off_r.q[:, i])[0]) for i in range(off_r.q.shape[1]))

    assert on < 1e-9
    assert off < 1e-6      # far looser than on-grid, and that is the point


def test_interpolation_degree_stays_odd_on_short_grids(monkeypatch):
    """Regression: capping the degree at the grid size could land on an even one.

    scipy 1.10, the floor declared in pyproject.toml, builds its not-a-knot
    interpolant for odd degrees only, so an even degree is a crash for anyone
    on the oldest version we claim to support. It happens whenever a
    high-order method is asked for t_eval output over very few steps.
    """
    seen = []
    real = ivp.make_interp_spline

    def spy(x, y, k, **kwargs):
        seen.append(k)
        return real(x, y, k=k, **kwargs)

    monkeypatch.setattr(ivp, "make_interp_spline", spy)
    for method, n_steps in (("yoshida6", 4), ("yoshida8", 6), ("verlet", 4)):
        solve((0.0, 1.0), SHO_Q0, SHO_P0, method=method, n_steps=n_steps,
              t_eval=np.array([0.3]), **SHO)
    assert seen
    assert all(k % 2 == 1 for k in seen), seen