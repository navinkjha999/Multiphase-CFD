"""
multiphase_pipe_solver.py
=========================
Multiphase Flow From Scratch — Part 1 companion solver.

1-D gas–liquid slug flow in a horizontal closed pipe (fixed ends, fixed
pressure drop), homogeneous mixture model + VOF-style volume-fraction
advection with first-order upwind.

NO BLACK BOX policy:
  Every equation used here is derived on screen in mp01_multiphase_pipe.py
  before it appears in code. Steps are numbered to match the episode's
  code-walkthrough scene (MP01_S6_CodeWalkthrough).

Physics summary
---------------
  Volume fraction (gas):   alpha_t + u * alpha_x = 0          (VOF advection)
  Mixture density:         rho_m = alpha*rho_g + (1-alpha)*rho_l
  Mixture viscosity:       mu_m  = alpha*mu_g  + (1-alpha)*mu_l
  Momentum (steady, 1-D):  dP = f * (L/D) * (rho_m/2) * u^2   (Darcy–Weisbach)
  Friction factor:         laminar 64/Re, turbulent Haaland (explicit)

Numerics
--------
  First-order upwind (u > 0):
      alpha_i^{n+1} = alpha_i^n - C * (alpha_i^n - alpha_{i-1}^n)
  CFL condition:  C = u*dt/dx <= 1  (we use 0.9)

Verification
------------
  Liquid volume balance:  d/dt ∫(1-alpha) A dx  =  A*u*[(1-alpha_in) - (1-alpha_out)]
  Reported as a relative mass-conservation error (must be < 1e-10 with upwind,
  since upwind is exactly conservative for constant u).

Run:  py -3.11 multiphase_pipe_solver.py   (Windows)
      python3 multiphase_pipe_solver.py    (Linux)
Outputs: mp01_results.npz  (+ console report)
"""

import numpy as np

# ----------------------------------------------------------------------
# STEP 1 — Geometry and grid
# ----------------------------------------------------------------------
L = 10.0          # pipe length [m]
D = 0.05          # inner diameter [m]
N = 400           # number of cells
x = np.linspace(0.0, L, N)
dx = x[1] - x[0]
A = np.pi * D**2 / 4.0        # cross-sectional area [m^2]
eps_rough = 4.5e-5            # commercial steel roughness [m]

# ----------------------------------------------------------------------
# STEP 2 — Phase properties (air–water at ~20 C, Kathmandu ~86 kPa)
# ----------------------------------------------------------------------
rho_l, rho_g = 998.0, 1.02    # kg/m^3  (gas density at 86 kPa!)
mu_l,  mu_g  = 1.0e-3, 1.8e-5 # Pa*s

# Inlet slug pattern: gas slug of length L_slug every L_period of travel
L_slug   = 1.2                # gas slug length [m]
L_period = 3.0                # slug spacing (period) [m]

def alpha_inlet(t, u):
    """Gas volume fraction fed at the inlet: square-wave slug train."""
    s = (u * t) % L_period
    return 1.0 if s < L_slug else 0.0

# ----------------------------------------------------------------------
# STEP 3 — Mixture properties (homogeneous model)
# ----------------------------------------------------------------------
def mixture_props(alpha):
    rho_m = alpha * rho_g + (1.0 - alpha) * rho_l
    mu_m  = alpha * mu_g  + (1.0 - alpha) * mu_l
    return rho_m, mu_m

# ----------------------------------------------------------------------
# STEP 4 — Mixture velocity from the momentum balance
#           dP = f (L/D) (rho_m/2) u^2 , f = f(Re) -> fixed-point iterate
# ----------------------------------------------------------------------
dP = 2000.0                   # imposed pressure drop [Pa]

def friction_factor(Re):
    if Re < 2300.0:
        return 64.0 / max(Re, 1.0)
    # Haaland (1983), explicit approximation of Colebrook:
    inv_sqrt_f = -1.8 * np.log10((eps_rough / (3.7 * D))**1.11 + 6.9 / Re)
    return 1.0 / inv_sqrt_f**2

def solve_velocity(alpha_mean, tol=1e-10, max_iter=100):
    """Fixed-point iteration: guess u -> Re -> f -> new u."""
    rho_m, mu_m = mixture_props(alpha_mean)
    u = 1.0
    for _ in range(max_iter):
        Re = rho_m * u * D / mu_m
        f = friction_factor(Re)
        u_new = np.sqrt(2.0 * dP * D / (f * L * rho_m))
        if abs(u_new - u) < tol:
            return u_new, f, Re
        u = u_new
    return u, f, Re

alpha_mean_design = L_slug / L_period          # time-averaged inlet fraction
u, f_D, Re = solve_velocity(alpha_mean_design)

# ----------------------------------------------------------------------
# STEP 5 — Upwind advection of alpha with CFL-limited dt
# ----------------------------------------------------------------------
CFL = 0.9
dt = CFL * dx / u
T_end = 2.5 * L / u            # enough time for slugs to cross 2.5x
n_steps = int(np.ceil(T_end / dt))

def upwind_step(alpha, a_in):
    """One explicit upwind step with a GHOST CELL at the inlet.

    Overwriting cell 0 with the inlet value (a Dirichlet 'stamp') is NOT
    conservative — the first cell gains/loses volume that no flux accounts
    for. Instead we feed a_in as a ghost value so cell 0 is updated by the
    same flux-difference rule as every other cell:

        new[0] = alpha[0] - C*(alpha[0] - a_in)

    Then the discrete gas-volume change per step is exactly
        A*u*dt*(a_in - alpha_out),
    and the balance closes to machine precision.
    """
    C = u * dt / dx
    new = np.empty_like(alpha)
    new[0]  = alpha[0]  - C * (alpha[0]  - a_in)
    new[1:] = alpha[1:] - C * (alpha[1:] - alpha[:-1])
    return new

# ----------------------------------------------------------------------
# STEP 6 — Time loop (+ liquid-volume bookkeeping for verification)
# ----------------------------------------------------------------------
alpha = np.zeros(N)            # start full of liquid
snapshots, snap_times = [], []
n_snap = 120
snap_every = max(1, n_steps // n_snap)

V_liq0 = A * np.sum(1.0 - alpha) * dx      # initial liquid volume
net_liq_inflow = 0.0                       # ∫ A u [(1-a_in)-(1-a_out)] dt

t = 0.0
for step in range(n_steps):
    a_in = alpha_inlet(t, u)
    # flux bookkeeping BEFORE the update (consistent with upwind fluxes)
    net_liq_inflow += A * u * ((1.0 - a_in) - (1.0 - alpha[-1])) * dt
    alpha = upwind_step(alpha, a_in)
    t += dt
    if step % snap_every == 0:
        snapshots.append(alpha.copy())
        snap_times.append(t)

snapshots = np.array(snapshots)
snap_times = np.array(snap_times)

# ----------------------------------------------------------------------
# STEP 7 — Post-processing: holdup, pressure gradient, mass check
# ----------------------------------------------------------------------
V_liq_end = A * np.sum(1.0 - alpha) * dx
mass_err = abs((V_liq_end - V_liq0) - net_liq_inflow) / max(V_liq0, 1e-30)

holdup = 1.0 - snapshots.mean(axis=1)      # liquid holdup vs time
rho_m_mean, _ = mixture_props(alpha_mean_design)
dPdx = dP / L

report = f"""
================ MP01 solver report ================
Grid                : N = {N}, dx = {dx*1000:.2f} mm
Mixture velocity    : u = {u:.3f} m/s  (f = {f_D:.5f}, Re = {Re:,.0f})
Time step           : dt = {dt*1000:.3f} ms  (CFL = {CFL})
Steps / snapshots   : {n_steps} / {len(snap_times)}
Mean inlet gas frac : {alpha_mean_design:.3f}
Final liquid holdup : {holdup[-1]:.3f}
Pressure gradient   : {dPdx:.1f} Pa/m
Liquid volume error : {mass_err:.3e}  (must be < 1e-10)
====================================================
"""

if __name__ == "__main__":
    print(report)
    np.savez(
        "mp01_results.npz",
        x=x, snapshots=snapshots, snap_times=snap_times,
        u=u, dt=dt, dP=dP, f_D=f_D, Re=Re,
        holdup=holdup, mass_err=mass_err,
        L=L, D=D, L_slug=L_slug, L_period=L_period,
    )
    print("Saved mp01_results.npz")
    assert mass_err < 1e-10, "Mass conservation FAILED"
    print("Mass conservation check: PASSED")
