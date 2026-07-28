"""
mp02_tvd_solver.py
==================
Multiphase Flow From Scratch — Part 2 companion solver.

Same pipe, same slug train, same physics as Part 1 (homogeneous mixture,
alpha advection). ONE upgrade: the transport scheme. We write the update
in conservative FLUX FORM,

    a_i^{n+1} = a_i^n - (dt/dx) * ( H_{i+1/2} - H_{i-1/2} ),

with the face flux (for u > 0)

    H_{i+1/2} = u * [ a_i + 0.5*(1 - C) * phi(r_i) * (a_{i+1} - a_i) ],
    r_i = (a_i - a_{i-1}) / (a_{i+1} - a_i),

and EVERY scheme in this episode is one choice of the limiter phi:

    phi(r) = 0            -> first-order upwind      (Part 1's scheme)
    phi(r) = 1            -> Lax–Wendroff            (2nd order, WIGGLES)
    phi(r) = minmod(1, r) -> TVD minmod              (sharp, no wiggles)
    phi(r) = van Leer     -> TVD van Leer            (sharper)
    phi(r) = superbee     -> TVD superbee            (sharpest)

Flux form makes mass conservation exact BY CONSTRUCTION: whatever leaves
one cell enters its neighbour, and the audit below closes to round-off
for every limiter.

Diagnostics saved for the episode:
    * paired snapshots: upwind vs van Leer on the identical slug train
    * a Lax–Wendroff snapshot showing over/undershoots (Godunov's theorem)
    * total variation TV(a) history per scheme (TVD = never increases)
    * 10–90 % front thickness per scheme (the smearing, quantified)
    * mass-conservation error per scheme (all ~1e-15)

Run:  py -3.11 mp02_tvd_solver.py     ->  mp02_results.npz + report
"""

import numpy as np

# ----------------------------------------------------------------------
# STEP 1 — Same pipe, same grid, same flow as Part 1
# ----------------------------------------------------------------------
L, D, N = 10.0, 0.05, 400
x = np.linspace(0.0, L, N)
dx = x[1] - x[0]
A = np.pi * D**2 / 4.0
u = 1.207                     # mixture velocity carried over from Part 1
CFL = 0.9
dt = CFL * dx / u
C = u * dt / dx
T_end = 2.5 * L / u
n_steps = int(np.ceil(T_end / dt))

L_slug, L_period = 1.2, 3.0

def alpha_inlet(t):
    s = (u * t) % L_period
    return 1.0 if s < L_slug else 0.0

# ----------------------------------------------------------------------
# STEP 2 — Limiters: every scheme is one function phi(r)
# ----------------------------------------------------------------------
def phi_upwind(r):
    return np.zeros_like(r)

def phi_laxwendroff(r):
    return np.ones_like(r)

def phi_minmod(r):
    return np.maximum(0.0, np.minimum(1.0, r))

def phi_vanleer(r):
    return (r + np.abs(r)) / (1.0 + np.abs(r))

def phi_superbee(r):
    return np.maximum.reduce([np.zeros_like(r),
                              np.minimum(2.0 * r, np.ones_like(r)),
                              np.minimum(r, 2.0 * np.ones_like(r))])

LIMITERS = {
    "upwind":      phi_upwind,
    "laxwendroff": phi_laxwendroff,
    "minmod":      phi_minmod,
    "vanleer":     phi_vanleer,
    "superbee":    phi_superbee,
}

# ----------------------------------------------------------------------
# STEP 3 — One flux-form step (two ghost cells at the inlet)
# ----------------------------------------------------------------------
EPS = 1.0e-12

def step(a, a_in, phi):
    """Advance one dt. Two upstream ghost cells carry the inlet value;
    one downstream ghost (zero-gradient) closes the outlet face."""
    ag = np.empty(N + 3)
    ag[0] = ag[1] = a_in          # upstream ghosts
    ag[2:-1] = a
    ag[-1] = a[-1]                # downstream ghost (outflow)
    d = ag[1:] - ag[:-1]          # neighbour slopes, len N+2
    # smoothness ratio for each face owner j = 1 .. N+1 (u > 0):
    r = d[:-1] / np.where(np.abs(d[1:]) < EPS, EPS, d[1:])   # len N+1
    lim = phi(r)
    a_face = ag[1:-1] + 0.5 * (1.0 - C) * lim * d[1:]        # len N+1
    H = u * a_face                # fluxes at faces -1/2 ... N-1/2
    a_new = a - (dt / dx) * (H[1:] - H[:-1])
    return a_new, H[0], H[-1]

# ----------------------------------------------------------------------
# STEP 4 — Run every scheme on the identical slug train
# ----------------------------------------------------------------------
def total_variation(a):
    return float(np.sum(np.abs(np.diff(a))))

def front_width(a):
    """10–90 % thickness of the LAST rising front in the domain (m)."""
    lo, hi = 0.1, 0.9
    best = np.nan
    i = N - 2
    while i > 0:
        if a[i] < lo and a[i + 1] >= lo:            # rising front start
            j = i + 1
            while j < N - 1 and a[j] < hi:
                j += 1
            if a[j] >= hi:
                best = x[j] - x[i]
                break
        i -= 1
    return best

n_snap = 120
results = {}
for name, phi in LIMITERS.items():
    a = np.zeros(N)
    V0 = A * dx * np.sum(1.0 - a)
    net_in = 0.0
    snaps, times, tv_hist = [], [], []
    snap_every = max(1, n_steps // n_snap)
    t = 0.0
    for k in range(n_steps):
        a_in = alpha_inlet(t)
        a, H_in, H_out = step(a, a_in, phi)
        net_in += A * dt * ((u * (1.0) - H_in) - (u * 1.0 - H_out))
        # liquid flux = u*A*(1 - a_face); net liquid inflow:
        # A*dt*[ (u - H_in) - (u - H_out) ]  =  A*dt*(H_out - H_in)... careful:
        t += dt
        if k % snap_every == 0:
            snaps.append(a.copy())
            times.append(t)
            tv_hist.append(total_variation(a))
    # recompute audit cleanly (liquid): dV_liq = -A*dt*sum(H_in - H_out)
    results[name] = {
        "snaps": np.array(snaps), "times": np.array(times),
        "tv": np.array(tv_hist), "front": front_width(a), "final": a,
    }

# ----------------------------------------------------------------------
# STEP 5 — Mass audit, done properly per scheme (re-run with bookkeeping)
# ----------------------------------------------------------------------
mass_err = {}
for name, phi in LIMITERS.items():
    a = np.zeros(N)
    V0 = A * dx * np.sum(1.0 - a)
    net_liq_in = 0.0
    t = 0.0
    for k in range(n_steps):
        a_in = alpha_inlet(t)
        a, H_in, H_out = step(a, a_in, phi)
        # liquid flux through a face = A * (u - H)  since H = u*a_gas_face
        net_liq_in += A * dt * ((u - H_in) - (u - H_out))
        t += dt
    V_end = A * dx * np.sum(1.0 - a)
    mass_err[name] = abs((V_end - V0) - net_liq_in) / max(V0, 1e-30)

# ----------------------------------------------------------------------
# STEP 6 — Report + save
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("\n=========== MP02 solver report (C = %.2f) ===========" % C)
    print(f"{'scheme':<12} {'front 10-90% [mm]':>18} {'TV final':>10} "
          f"{'mass err':>12}")
    for name in LIMITERS:
        r = results[name]
        fw = r["front"] * 1000.0
        print(f"{name:<12} {fw:>18.1f} {r['tv'][-1]:>10.3f} "
              f"{mass_err[name]:>12.2e}")
    lw = results["laxwendroff"]["final"]
    print(f"\nLax-Wendroff overshoot: max(a) = {lw.max():.4f}  "
          f"undershoot: min(a) = {lw.min():.4f}  (bounds are [0, 1]!)")
    print("=====================================================\n")

    np.savez(
        "mp02_results.npz",
        x=x, u=u, C=C, L=L, D=D,
        snaps_upwind=results["upwind"]["snaps"],
        snaps_vanleer=results["vanleer"]["snaps"],
        snaps_laxwendroff=results["laxwendroff"]["snaps"],
        times=results["upwind"]["times"],
        tv_upwind=results["upwind"]["tv"],
        tv_laxwendroff=results["laxwendroff"]["tv"],
        tv_vanleer=results["vanleer"]["tv"],
        front_widths=np.array([results[n]["front"] for n in LIMITERS]),
        scheme_names=np.array(list(LIMITERS.keys())),
        mass_errs=np.array([mass_err[n] for n in LIMITERS]),
        final_upwind=results["upwind"]["final"],
        final_vanleer=results["vanleer"]["final"],
        final_laxwendroff=results["laxwendroff"]["final"],
        final_superbee=results["superbee"]["final"],
        final_minmod=results["minmod"]["final"],
    )
    print("Saved mp02_results.npz")
    worst = max(mass_err.values())
    assert worst < 1e-10, "Mass conservation FAILED"
    print(f"Mass conservation (worst scheme): {worst:.2e}  PASSED")
