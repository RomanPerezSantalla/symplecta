"""`solve_symplectic_ivp`: the grid, the result, and what it refuses."""

import numpy as np
import pytest

from helpers import (
    NONSEP,
    NONSEP_H,
    NONSEP_P0,
    NONSEP_Q0,
    PENDULUM,
    SHO,
    SHO_P0,
    SHO_Q0,
    pendulum_state,
    sho_exact,
)
from symplecta import SymplecticResult
from symplecta import solve_symplectic_ivp as solve
from symplecta.methods import METHODS, VelocityVerlet

# --- result shape and layout --------------------------------------------


def test_result_uses_scipys_array_layout():
    """(n_dof, n_points), so res.q[i] is one coordinate's trajectory."""
    q0, p0 = np.array([1.0, 2.0, 3.0]), np.zeros(3)
    r = solve((0.0, 1.0), q0, p0, force=lambda t, q: -q, n_steps=10)
    assert isinstance(r, SymplecticResult)
    assert r.t.shape == (11,)
    assert r.q.shape == (3, 11)
    assert r.p.shape == (3, 11)
    assert r.y.shape == (6, 11)
    assert np.allclose(r.y[:3], r.q)
    assert np.allclose(r.y[3:], r.p)
    assert np.allclose(r.q[:, 0], q0)


def test_result_reports_the_method_and_evaluation_count():
    r = solve((0.0, 1.0), SHO_Q0, SHO_P0, method="verlet", n_steps=50, **SHO)
    assert r.method == "verlet"
    assert r.nfev == 100          # velocity Verlet: two force calls per step
    assert r.success and "reached the end" in r.message


# --- the fixed grid -----------------------------------------------------


def test_n_steps_gives_exactly_that_many_steps():
    r = solve((0.0, 1.0), SHO_Q0, SHO_P0, n_steps=200, **SHO)
    assert r.t.size == 201
    assert r.t[-1] == 1.0


def test_h_is_an_upper_bound_and_the_grid_lands_on_tf():
    with pytest.warns(RuntimeWarning, match="h reduced"):
        r = solve((0.0, 1.0), SHO_Q0, SHO_P0, h=0.08, **SHO)
    assert r.t.size - 1 == 13                 # ceil(1 / 0.08)
    assert r.t[-1] == pytest.approx(1.0)
    assert np.diff(r.t).max() < 0.08 + 1e-12  # never exceeds what was asked


def test_an_exactly_dividing_h_is_not_adjusted():
    r = solve((0.0, 1.0), SHO_Q0, SHO_P0, h=0.01, **SHO)
    assert r.t.size - 1 == 100


def test_backward_integration_retraces_a_forward_run():
    """h is a magnitude; direction comes from t_span."""
    q0, p0 = np.array([1.0]), np.array([0.3])
    fw = solve((0.0, 10.0), q0, p0, method="verlet", h=0.001, **SHO)
    bw = solve((10.0, 0.0), fw.q[:, -1], fw.p[:, -1], method="verlet",
               h=0.001, **SHO)
    assert bw.t[-1] == pytest.approx(0.0)
    assert bw.q[0, -1] == pytest.approx(q0[0], abs=1e-12)
    assert bw.p[0, -1] == pytest.approx(p0[0], abs=1e-12)


# symmetric methods undo themselves when run backwards; the others only return
# to within the error of the method
SYMMETRIC = {"verlet", "yoshida4", "yoshida6", "yoshida8", "rattle",
             "implicit_midpoint", "rattle4", "implicit_midpoint4"}


def _problem_for(name):
    """The test problem that matches a method's interface."""
    cls = METHODS[name]
    if cls.interface == "general":
        return NONSEP, NONSEP_Q0, NONSEP_P0
    if cls.handles_constraints:
        q0, p0 = pendulum_state()
        return PENDULUM, q0, p0
    return SHO, np.array([1.0]), np.array([0.3])


# SHAKE's own endpoint momentum is not tangent to the constraint, so starting a
# run from it warns. That is SHAKE's known weakness, not a failure here.
@pytest.mark.filterwarnings("ignore:p0 is not tangent:RuntimeWarning")
@pytest.mark.parametrize("name", sorted(METHODS))
def test_every_method_integrates_backwards(name):
    """Regression: RATTLE put h inside the matrix it Cholesky-factored.

    A negative step made that matrix negative definite, so every backward
    RATTLE run failed with a misleading "rank deficient" error. Only verlet
    was ever run backwards in the suite.
    """
    prob, q0, p0 = _problem_for(name)
    fw = solve((0.0, 2.0), q0, p0, method=name, h=0.01, **prob)
    bw = solve((2.0, 0.0), fw.q[:, -1], fw.p[:, -1], method=name, h=0.01,
               **prob)
    assert bw.success
    assert bw.t[0] == pytest.approx(2.0)
    assert bw.t[-1] == pytest.approx(0.0)
    gap = max(np.abs(bw.q[:, -1] - q0).max(), np.abs(bw.p[:, -1] - p0).max())
    assert gap < (1e-10 if name in SYMMETRIC else 5e-2)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "exactly one of `h` or `n_steps`"),
        ({"h": 0.1, "n_steps": 10}, "exactly one of `h` or `n_steps`"),
        ({"h": 0.0}, "non-zero"),
        ({"n_steps": 0}, "at least 1"),
    ],
)
def test_bad_grid_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        solve((0.0, 1.0), SHO_Q0, SHO_P0, **kwargs, **SHO)


def test_empty_t_span():
    with pytest.raises(ValueError, match="empty"):
        solve((1.0, 1.0), SHO_Q0, SHO_P0, h=0.1, **SHO)


def test_mismatched_initial_conditions():
    with pytest.raises(ValueError, match="same shape"):
        solve((0.0, 1.0), [1.0, 2.0], [0.0], h=0.1, force=lambda t, q: -q)


# --- t_eval -------------------------------------------------------------


def test_t_eval_interpolates_the_fixed_grid():
    times = np.linspace(0.0, 10.0, 7)
    r = solve((0.0, 10.0), SHO_Q0, SHO_P0, method="yoshida4", h=0.001,
              t_eval=times, **SHO)
    assert np.allclose(r.t, times)
    assert r.q.shape == (1, times.size)
    assert np.allclose(r.q[0], np.cos(times), atol=1e-8)
    assert r.energy.shape == times.shape


def test_t_eval_outside_the_interval_is_rejected():
    with pytest.raises(ValueError, match="outside the integrated interval"):
        solve((0.0, 1.0), SHO_Q0, SHO_P0, h=0.01, t_eval=[0.5, 2.0], **SHO)


def test_non_finite_inputs_are_rejected():
    """NaN compares false against everything, so range checks let it through."""
    with pytest.raises(ValueError, match="q0 contains non-finite"):
        solve((0.0, 1.0), np.array([np.nan]), np.array([0.0]),
              force=lambda t, q: -q, h=0.1)
    with pytest.raises(ValueError, match="t_eval contains non-finite"):
        solve((0.0, 1.0), SHO_Q0, SHO_P0, h=0.01,
              t_eval=np.array([np.nan]), **SHO)


def test_a_run_that_goes_non_finite_is_a_failure_not_a_result():
    """Regression: overflow gave NaN trajectories reported as success.

    Nothing raises when a step overflows, so the state turns non-finite and
    stays that way to the end. h here is far past the stability limit of the
    oscillator on purpose; the same thing happens to a force with a
    singularity in it.
    """
    with np.errstate(all="ignore"):
        r = solve((0.0, 3999.0), np.array([1.0]), np.array([0.0]),
                  force=lambda t, q: -q, method="verlet", h=3.0)
    assert not r.success
    assert "non-finite" in r.message
    # what is returned is the part that was still finite
    assert np.isfinite(r.q).all()
    assert np.isfinite(r.p).all()


def test_a_non_finite_step_stops_before_the_next_callback():
    """Regression: the check ran once at the end instead of after each step.

    A force entitled to reject nonsense was handed the NaN state and raised
    out of the solver, instead of the run coming back as a failed one.
    """
    def strict(t, q):
        if not np.isfinite(q).all():
            raise ValueError("force got a non-finite q")
        return -q

    with np.errstate(all="ignore"):
        r = solve((0.0, 3999.0), np.array([1.0]), np.array([0.0]),
                  force=strict, method="verlet", h=3.0)
    assert not r.success
    assert "non-finite" in r.message
    assert np.isfinite(r.q).all()


@pytest.mark.parametrize("name", ["verlet", "yoshida4", "yoshida6", "yoshida8"])
def test_the_force_is_never_evaluated_at_a_non_finite_state(name):
    """Regression: these methods evaluate the force several times per step.

    The first evaluation can leave the state non-finite, and the second was
    handed it long before the driver's between-step check ran. A force
    entitled to reject nonsense then raised straight out of the solver.
    """
    def fussy(t, q):
        np.asarray_chkfinite(q)
        return np.full_like(q, np.nan)

    r = solve((0.0, 1.0), np.array([1.0]), np.array([0.0]),
              force=fussy, method=name, n_steps=2)
    assert not r.success
    assert "non-finite" in r.message
    assert np.isfinite(r.q).all()


def test_a_later_failure_does_not_hide_an_earlier_non_finite_state():
    """Regression: the end-of-run check was skipped once anything else failed.

    The run then came back reporting the later failure, with the NaN still
    sitting in the trajectory it returned.
    """
    calls = {"n": 0}

    def gives_up_late(t, q):
        calls["n"] += 1
        if calls["n"] > 1000:
            raise RuntimeError("force gave up")
        return -q

    with np.errstate(all="ignore"):
        r = solve((0.0, 3999.0), np.array([1.0]), np.array([0.0]),
                  force=gives_up_late, method="verlet", h=3.0)
    assert not r.success
    assert "non-finite" in r.message
    assert np.isfinite(r.q).all()


# --- choosing a method --------------------------------------------------


def test_a_method_instance_may_be_passed_directly():
    r = solve((0.0, 1.0), SHO_Q0, SHO_P0, method=VelocityVerlet(), h=0.01,
              **SHO)
    assert r.success
    assert r.method == "VelocityVerlet"


def test_options_are_forwarded_to_a_named_method():
    q0, p0 = pendulum_state()
    r = solve((0.0, 1.0), q0, p0, method="shake", h=0.01, tol=1e-8,
              max_iter=10, **PENDULUM)
    assert r.success


def test_options_alongside_an_instance_are_refused():
    with pytest.raises(TypeError, match="only accepted when `method` is a name"):
        solve((0.0, 1.0), SHO_Q0, SHO_P0, method=VelocityVerlet(), h=0.01,
              tol=1e-8, **SHO)


def test_unknown_method_lists_the_valid_ones():
    with pytest.raises(ValueError, match="unknown method"):
        solve((0.0, 1.0), SHO_Q0, SHO_P0, method="banana", h=0.01, **SHO)


def test_a_named_method_that_does_not_take_the_option():
    with pytest.raises(TypeError, match="does not accept"):
        solve((0.0, 1.0), SHO_Q0, SHO_P0, method="verlet", h=0.01,
              tol=1e-8, **SHO)


# --- refusing combinations that would be silently wrong -----------------


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "no Hamiltonian given"),
        ({"force": lambda t, q: -q, **NONSEP}, "give either"),
        ({**NONSEP_H, "mass": 2.0}, "`mass` belongs to the separable form"),
        ({**NONSEP_H, "potential": lambda t, q: 0.0},
         "`potential` belongs to the separable form"),
        ({**NONSEP_H, "constraints": PENDULUM["constraints"]},
         "only supported for separable"),
    ],
)
def test_incoherent_hamiltonian_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        solve((0.0, 1.0), SHO_Q0, SHO_P0, h=0.01, **kwargs)


def test_explicit_method_on_a_general_system_is_refused():
    """It would run, and return a trajectory that is neither symplectic
    nor convergent - the failure mode this check exists to prevent."""
    with pytest.raises(ValueError, match="consumes a separable system"):
        solve((0.0, 1.0), NONSEP_Q0, NONSEP_P0, method="verlet", h=0.01,
              **NONSEP)


def test_general_method_on_a_separable_system_is_refused():
    with pytest.raises(ValueError, match="consumes a general system"):
        solve((0.0, 1.0), SHO_Q0, SHO_P0, method="implicit_midpoint", h=0.01,
              **SHO)


def test_constrained_system_through_an_unconstrained_method_is_refused():
    q0, p0 = pendulum_state()
    with pytest.raises(ValueError, match="carries constraints"):
        solve((0.0, 1.0), q0, p0, method="verlet", h=0.01, **PENDULUM)


def test_constrained_method_without_constraints_is_refused():
    with pytest.raises(ValueError, match="no constraints were given"):
        solve((0.0, 1.0), SHO_Q0, SHO_P0, method="rattle", h=0.01, **SHO)


def test_constraints_may_be_a_mapping_or_a_Constraints():
    q0, p0 = pendulum_state()
    r = solve((0.0, 1.0), q0, p0, method="shake", h=0.01, **PENDULUM)
    assert r.success


def test_a_malformed_constraints_mapping_says_what_it_needs():
    q0, p0 = pendulum_state()
    with pytest.raises(ValueError, match="'g' and 'jac'"):
        solve((0.0, 1.0), q0, p0, method="shake", h=0.01,
              force=PENDULUM["force"], constraints={"g": lambda q: q})


# --- failure handling ---------------------------------------------------


def test_a_step_that_cannot_converge_truncates_instead_of_raising():
    """scipy-like: keep the partial trajectory and report where it stopped."""
    r = solve((0.0, 50.0), NONSEP_Q0, NONSEP_P0, method="implicit_midpoint",
              h=5.0, max_iter=3, **NONSEP)
    assert not r.success
    assert r.t.size < 11
    assert "did not converge" in r.message
    assert r.q.shape[1] == r.t.size          # arrays truncated in step
    assert r.p.shape[1] == r.t.size


def test_t_eval_after_a_failed_run_is_an_error_not_a_guess():
    with pytest.raises(RuntimeError, match="integration failed"):
        solve((0.0, 50.0), NONSEP_Q0, NONSEP_P0, method="implicit_midpoint",
              h=5.0, max_iter=3, t_eval=[0.0, 10.0], **NONSEP)


# --- every method reachable through the public API ----------------------


@pytest.mark.parametrize("name", sorted(METHODS))
def test_every_registered_method_runs_through_the_driver(name):
    if METHODS[name].handles_constraints:
        q0, p0 = pendulum_state()
        problem = PENDULUM
    elif METHODS[name].interface == "general":
        q0, p0, problem = NONSEP_Q0, NONSEP_P0, NONSEP
    else:
        q0, p0, problem = SHO_Q0, SHO_P0, SHO
    r = solve((0.0, 1.0), q0, p0, method=name, h=0.01, **problem)
    assert r.success
    assert r.t.size == 101
    assert np.all(np.isfinite(r.q)) and np.all(np.isfinite(r.p))


def test_the_documented_example_reproduces_the_exact_solution():
    r = solve((0.0, 10.0), SHO_Q0, SHO_P0, method="yoshida4", h=0.001, **SHO)
    exact_q, exact_p = sho_exact(10.0)
    assert r.q[0, -1] == pytest.approx(exact_q[0], abs=1e-10)
    assert r.p[0, -1] == pytest.approx(exact_p[0], abs=1e-10)
