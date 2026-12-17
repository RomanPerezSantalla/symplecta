# Symplectic Versus Adaptive

## Introduction

This document aims to compare symplecta with DOP853, the best solver that scipy can offer. 

It is important to note that
symplectic versus adaptive is kind of a misnomer, as a symplectic method can also have adaptive time steps. However,
at the time of writing, symplecta includes no time-adaptive methods, so what we are truly comparing is the advantages
and disadvantages of the symplectic methods against the best scipy solver on 2 widely-known real-world problems.

Every result below can be reproduced with the code blocks in this document. Run the imports first, then the blocks of
a section in order. The box under each block is what it printed when this was written; times depend on the machine,
the ratios between methods do not.

```python
import time

import numpy as np
from scipy.integrate import solve_ivp

from symplecta import solve_symplectic_ivp
```

## 1. What DOP853 is

DOP853 is scipy's highest-order explicit solver. It is a Runge-Kutta method of order 8(5,3), by Dormand and Prince, 
implemented by Hairer and Wanner. The original paper is Prince, P. J. & Dormand, J. R. (1981). High order embedded
Runge-Kutta formulae. *Journal of Computational and Applied Mathematics* **7**, 67–75.
[doi:10.1016/0771-050X(81)90010-3](https://doi.org/10.1016/0771-050X%2881%2990010-3)

This is an adaptive method because it estimates its own error every step and changes the step size to keep it below 
`rtol`. It is not symplectic, so its energy drifts unbounded, but at a tight `rtol` the drift per step is very small.
This drift could be small enough for it to outperform symplectic methods in certain problems, and this is what we 
test here.

## 2. The Kepler orbit

The problem to be solved is finding the position as a function of time of an object in an inverse-distance potential.
The general setup is given by potentials of the kind $V(r)\propto r^{-1}$, and the particular potential we chose is:
$$
V(q) = -\frac{1}{|q|}
$$
Taking initial conditions with $e=0.5$ to be:
$$
q_0 = \left(1 - e, 0\right), \qquad
p_0 = \left(0, \sqrt{\frac{1 + e}{1 - e}}\right), \qquad 
$$
We measured the drift after 1000 orbits, and we compared the algorithms at equal cost, taking equal cost to mean
the number of force evaluations, as that is what increases computational cost the most when the forces are expensive.

```python
ECC = 0.5
q0 = np.array([1 - ECC, 0.0])
p0 = np.array([0.0, np.sqrt((1 + ECC) / (1 - ECC))])
TF = 2 * np.pi * 1000          # 1000 orbits


def force(t, q):
    return -q / np.linalg.norm(q) ** 3


def potential(t, q):
    return -1 / np.linalg.norm(q)


def energy(q, p):
    return 0.5 * p @ p + potential(0, q)


def angular_momentum(q, p):
    return q[0] * p[1] - q[1] * p[0]


def rhs(t, y):
    return np.concatenate([y[2:], force(t, y[:2])])


E0, L0 = energy(q0, p0), angular_momentum(q0, p0)
```

```python
def report(label, nfev, q, p, seconds):
    print(f"{label:<24} {nfev:>8} force evaluations   "
          f"energy error {abs(energy(q, p) - E0) / abs(E0):.1e}   "
          f"angular momentum error {abs(angular_momentum(q, p) - L0) / abs(L0):.1e}   "
          f"{seconds:.1f} s")


for rtol in (1e-6, 1e-9):
    start = time.perf_counter()
    dop = solve_ivp(rhs, (0, TF), np.concatenate([q0, p0]), method="DOP853",
                    rtol=rtol, atol=rtol * 1e-2, t_eval=[TF])
    report(f"DOP853, rtol={rtol:g}", dop.nfev, dop.y[:2, -1], dop.y[2:, -1],
           time.perf_counter() - start)

    # yoshida6 evaluates the force 7 times per step, so this spends the same budget
    start = time.perf_counter()
    res = solve_symplectic_ivp((0, TF), q0, p0, method="yoshida6", n_steps=dop.nfev // 7,
                               force=force, potential=potential)
    report("yoshida6, same budget", res.nfev, res.q[:, -1], res.p[:, -1],
           time.perf_counter() - start)
```

```text
DOP853, rtol=1e-06         237569 force evaluations   energy error 1.3e-03   angular momentum error 1.6e-04   3.3 s
yoshida6, same budget      237566 force evaluations   energy error 1.2e-04   angular momentum error 3.1e-14   3.4 s
DOP853, rtol=1e-09         473849 force evaluations   energy error 2.5e-06   angular momentum error 4.6e-07   6.6 s
yoshida6, same budget      473844 force evaluations   energy error 7.2e-09   angular momentum error 5.6e-15   6.8 s
```

For the same cost and about the same time, yoshida6 ends with less energy error, and keeps
angular momentum to round-off because the method preserves it exactly. DOP853's error keeps growing with the run,
yoshida6's does not.

## 3. The double pendulum

For a less flattering example, we also explore the double pendulum with both the formulations supported by symplecta.
The usual method is through joint angles which leads to a non-separable system to be solved with the implicit midpoint 
method and in Cartesian coordinates as a constraint system where we use RATTLE. Here the initial conditions are:
$$
q_0 = \left(2, 2\right) = \left(\sin 2,\ -\cos 2,\ 2\sin 2,\ -2\cos 2\right)
\approx \left(0.909,\ 0.416,\ 1.819,\ 0.832\right) \qquad
p_0 = 0
$$
where we have used the joint angles formulation first and the cartesian coordinates second.

```python
G = 9.81


def H(t, q, p):
    d = q[0] - q[1]
    a = p[0] ** 2 + 2 * p[1] ** 2 - 2 * p[0] * p[1] * np.cos(d)
    b = 1 + np.sin(d) ** 2
    return a / (2 * b) - 2 * G * np.cos(q[0]) - G * np.cos(q[1])


def dHdp(t, q, p):
    d = q[0] - q[1]
    b = 1 + np.sin(d) ** 2
    return np.array([(p[0] - p[1] * np.cos(d)) / b, (2 * p[1] - p[0] * np.cos(d)) / b])


def dHdq(t, q, p):
    d = q[0] - q[1]
    a = p[0] ** 2 + 2 * p[1] ** 2 - 2 * p[0] * p[1] * np.cos(d)
    b = 1 + np.sin(d) ** 2
    dkin = (2 * p[0] * p[1] * np.sin(d) * b - a * np.sin(2 * d)) / (2 * b * b)
    return np.array([dkin + 2 * G * np.sin(q[0]), -dkin + G * np.sin(q[1])])


def rhs(t, y):
    return np.concatenate([dHdp(t, y[:2], y[2:]), -dHdq(t, y[:2], y[2:])])


th0, pth0 = np.array([2.0, 2.0]), np.zeros(2)
E0 = H(0, th0, pth0)

# the same pendulum in Cartesian coordinates, with the two rods as constraints
x1 = np.array([np.sin(2.0), -np.cos(2.0)])
x0 = np.concatenate([x1, 2 * x1])
cartesian = {
    "force": lambda t, x: np.array([0.0, -G, 0.0, -G]),
    "potential": lambda t, x: G * (x[1] + x[3]),
    "constraints": {
        "g": lambda x: np.array([x[0] ** 2 + x[1] ** 2 - 1,
                                 (x[2] - x[0]) ** 2 + (x[3] - x[1]) ** 2 - 1]),
        "jac": lambda x: np.array([
            [2 * x[0], 2 * x[1], 0.0, 0.0],
            [-2 * (x[2] - x[0]), -2 * (x[3] - x[1]), 2 * (x[2] - x[0]), 2 * (x[3] - x[1])],
        ]),
    },
}
```

```python
def worst(energies):
    return np.abs(np.asarray(energies) - E0).max() / abs(E0)


for method, rtol in (("RK45", 1e-3), ("RK45", 1e-8), ("DOP853", 1e-10)):
    start = time.perf_counter()
    sol = solve_ivp(rhs, (0, 200), np.concatenate([th0, pth0]), method=method,
                    rtol=rtol, atol=rtol * 1e-2)
    energies = [H(0, sol.y[:2, i], sol.y[2:, i]) for i in range(sol.y.shape[1])]
    print(f"{method}, rtol={rtol:g}: max energy error {worst(energies):.1e}, "
          f"{time.perf_counter() - start:.1f} s")

start = time.perf_counter()
res = solve_symplectic_ivp((0, 200), th0, pth0, method="implicit_midpoint4", h=0.01,
                           dHdq=dHdq, dHdp=dHdp, hamiltonian=H)
print(f"implicit_midpoint4, h=0.01: max energy error {worst(res.energy):.1e}, "
      f"{time.perf_counter() - start:.1f} s")

start = time.perf_counter()
res = solve_symplectic_ivp((0, 200), x0, np.zeros(4), method="rattle4", h=0.01, **cartesian)
print(f"rattle4, h=0.01: max energy error {worst(res.energy):.1e}, "
      f"{time.perf_counter() - start:.1f} s")
```

```text
RK45, rtol=0.001: max energy error 5.4e+23, 1.9 s
RK45, rtol=1e-08: max energy error 7.2e-06, 1.8 s
DOP853, rtol=1e-10: max energy error 6.4e-09, 2.2 s
implicit_midpoint4, h=0.01: max energy error 4.5e-05, 24.8 s
rattle4, h=0.01: max energy error 6.1e-05, 20.6 s
```

We can see that if we keep scipy at its default tolerance, the error blows up. However, if we tighten the tolerance,
we can see that DOP853 beats both symplecta methods, on energy and speed.

### Why adaptive wins here

```python
sol = solve_ivp(rhs, (0, 200), np.concatenate([th0, pth0]), method="DOP853",
                rtol=1e-10, atol=1e-12)
steps = np.diff(sol.t)
print(f"{steps.size} steps, sizes from {steps.min():.1e} to {steps.max():.3f}, "
      f"median {np.median(steps):.4f}")
```

```text
7678 steps, sizes from 7.1e-04 to 0.116, median 0.0234
```

The adaptive method wins on the double pendulum because of 2 main reasons:
* The step size for the adaptive method ranges over a factor of 165. This is because the pendulum swings calmly most
of the time. In those periods a small step size is not needed, however, when the pendulum does enter an erratic phase
you do need the precision. Using a constant step-size for both regimes leads to either wasting evaluations when
the pendulum is calm, or missing them when it is erratic.
* The structure of the problem forces symplecta's most expensive methods: constrained or non-separable. Furthermore,
these methods are only implemented up to order 4 at most and require five solves per step.

### Drift over longer runs

```python
for method, rtol in (("RK45", 1e-8), ("DOP853", 1e-10)):
    for tf in (200, 2000):    # 20000 also works, but takes over a minute for each
        sol = solve_ivp(rhs, (0, tf), np.concatenate([th0, pth0]), method=method,
                        rtol=rtol, atol=rtol * 1e-2, t_eval=[tf])
        error = abs(H(0, sol.y[:2, -1], sol.y[2:, -1]) - E0) / abs(E0)
        print(f"{method}, rtol={rtol:g}, t={tf}: energy error {error:.1e}")
```

```text
RK45, rtol=1e-08, t=200: energy error 7.2e-06
RK45, rtol=1e-08, t=2000: energy error 1.2e-04
DOP853, rtol=1e-10, t=200: energy error 5.0e-09
DOP853, rtol=1e-10, t=2000: energy error 1.9e-07
```

Here we can see that RK45 drifts steadily and passes symplecta's bounded band at around t = 1000. DOP853 at this 
tolerance doesn't pass it even at t = 20000.

## 4. Choosing between them

Which one should be used for a real problem then? The examples give a hint: if the problem is separable, runs for
very long, forces are expensive or there is interest in conserved quantities that must hold exactly, then symplectic
is preferred. On the other hand, if the timescales are uneven or the run is short to moderate and a tight tolerance 
can be afforded, then adaptive is probably a more efficient option.

## 5. Can you have both?

Adaptive stepping in scipy's fashion breaks symplecticity, which is why the methods in symplecta use a fixed step.
To keep the methods symplectic, time transformations are needed. This is open work to be included in the library.
