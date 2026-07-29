"""
mp03_waterhammer_solver.py
==========================
Multiphase Flow From Scratch — Part 3 companion solver.

Water hammer in the SAME pipe as Parts 1–2, but now pressure is a dynamic
variable with its own wave speed. A downstream valve slams shut; a pressure
wave races back up the pipe. We solve the classic 1-D water-hammer system
by the Method of Characteristics (MOC) — the tool used in real hydraulic
transient analysis.

Governing system (elastic water hammer, friction included)
----------------------------------------------------------
  Continuity :  H_t + (a^2/g) V_x = 0
  Momentum   :  V_t + g H_x + f V|V| / (2D) = 0
where H = piezometric head [m], V = velocity [m/s], a = wave speed [m/s].

Along the characteristics  dx/dt = ±a  these collapse to ODEs:

  C+ :  H_P = H_A - B (V_P - V_A) - R V_A |V_A|
  C- :  H_P = H_B + B (V_P - V_B) + R V_B |V_B|
     B = a / (g A_pipe_area)    (here per-unit, using a/g),  R = f dx /(2 g D A^2)

We use the head form with B = a/g and lumped friction, standard Wylie–Streeter.

Boundary conditions
-------------------
  Upstream  : constant-head reservoir, H = H0.
  Downstream: valve. tau(t) = fractional opening, 1 -> 0 over t_close.
              V = V0 * tau * sqrt(H / H0)   (orifice law).

THREE runs, same slam
--------------------
  1. "rigid"  : instantaneous closure, no gas   -> textbook Joukowsky spike
  2. "gas"    : a trapped gas pocket at the valve (polytropic accumulator)
  3. "slow"   : gradual closure over many wave-return times (mitigation)

Verification
-----------
  Joukowsky: for instantaneous closure the head rise is  dH = a*V0/g.
  We compare the solver's first peak to a*V0/g (should match within the
  spatial/temporal resolution, a few percent).

Run:  py -3.11 mp03_waterhammer_solver.py  ->  mp03_results.npz + report
"""

import numpy as np

# ----------------------------------------------------------------------
# STEP 1 — Pipe, fluid, wave speed (same 10 m pipe as Parts 1–2)
# ----------------------------------------------------------------------
L, D = 10.0, 0.05
A_pipe = np.pi * D**2 / 4.0
g = 9.81
a = 1200.0                    # pressure wave speed in water-filled steel [m/s]
f = 0.023                     # Darcy friction factor (from Part 1)
V0 = 1.207                    # initial steady velocity (carried from Part 1)
H0 = 50.0                     # upstream reservoir head [m]

# ----------------------------------------------------------------------
# STEP 2 — MOC grid: dt tied to dx by the Courant condition dx = a*dt
# ----------------------------------------------------------------------
N = 200                       # reaches
dx = L / N
dt = dx / a                   # MOC requires a*dt = dx exactly
x = np.linspace(0.0, L, N + 1)
B = a / g                     # impedance, velocity-head form  [s]
R = f * dx / (2.0 * g * D)    # friction, velocity-head form (NO area/A^2 —
                              # that convention belongs to the discharge form
                              # and was the source of the overflow).

# how long to simulate: several wave round-trips (period = 4L/a)
T_period = 4.0 * L / a
n_steps = int(np.ceil(6.0 * T_period / dt))

# ----------------------------------------------------------------------
# STEP 3 — Valve law: tau(t) closes 1 -> 0 over t_close
# ----------------------------------------------------------------------
def tau_of(t, t_close):
    if t_close <= 0.0:
        return 0.0                       # instantaneous slam
    return max(0.0, 1.0 - t / t_close)

# ----------------------------------------------------------------------
# STEP 4 — One MOC time step (interior + both boundaries)
# ----------------------------------------------------------------------
def moc_step(H, V, t, t_close, gas=None):
    Hn, Vn = H.copy(), V.copy()
    # interior nodes: intersect C+ from i-1 and C- from i+1
    for i in range(1, N):
        Cp = H[i-1] + B * V[i-1] - R * V[i-1] * abs(V[i-1])
        Cm = H[i+1] - B * V[i+1] + R * V[i+1] * abs(V[i+1])
        Hn[i] = 0.5 * (Cp + Cm)
        Vn[i] = (Cp - Cm) / (2.0 * B)
    # upstream reservoir (node 0): H fixed, only C- available
    Hn[0] = H0
    Cm0 = H[1] - B * V[1] + R * V[1] * abs(V[1])
    Vn[0] = (Hn[0] - Cm0) / B
    # downstream valve (node N): only C+ available
    Cp = H[N-1] + B * V[N-1] - R * V[N-1] * abs(V[N-1])
    tau = tau_of(t + dt, t_close)
    if gas is None:
        # orifice: V = Cv * sqrt(H), Cv from steady state, with C+ closure
        # Cv = V0 / sqrt(H0); solve H = Cp - B V and V = tau*Cv*sqrt(H)
        if tau <= 1e-9:
            Vn[N] = 0.0
            Hn[N] = Cp                      # dead end: H = C+ (V=0)
        else:
            Cv = tau * V0 / np.sqrt(H0)
            # V = Cv*sqrt(Cp - B V)  -> quadratic in V
            #  V^2 = Cv^2 (Cp - B V) -> V^2 + Cv^2 B V - Cv^2 Cp = 0
            disc = (Cv**2 * B)**2 + 4.0 * Cv**2 * max(Cp, 0.0)
            Vn[N] = (-Cv**2 * B + np.sqrt(disc)) / 2.0
            Hn[N] = Cp - B * Vn[N]
    else:
        # Trapped gas pocket at the closed valve = polytropic accumulator.
        # The valve is shut, so ALL incoming liquid compresses the pocket.
        #   continuity : dVol/dt = -A_pipe * V_N   (inflow shrinks the gas)
        #   gas law    : Habs = Habs0 (Vol0/Vol)^k     (polytropic)
        #   C+ at end  : H_N = Cp - B V_N
        # Couple them by an explicit predictor on V_N from the current C+
        # and last pocket head, then update volume, then correct head.
        Vol, k, Habs0, Vol0 = gas["Vol"], gas["k"], gas["Habs0"], gas["Vol0"]
        H_pocket = Habs0 * (Vol0 / Vol) ** k - 10.3      # gauge head now
        Vn[N] = (Cp - H_pocket) / B                      # from C+ characteristic
        Vol_new = max(Vol - A_pipe * Vn[N] * dt, 1e-7)   # inflow compresses gas
        Hn[N] = Habs0 * (Vol0 / Vol_new) ** k - 10.3
        gas["Vol"] = Vol_new
    return Hn, Vn

# ----------------------------------------------------------------------
# STEP 5 — Run a scenario
# ----------------------------------------------------------------------
def run(t_close, gas_pocket=False, label=""):
    H = H0 - (R / dx) * 0.0 + np.zeros(N + 1)   # start at reservoir head
    H[:] = H0
    V = np.full(N + 1, V0)
    gas = None
    if gas_pocket:
        Vol0 = 0.02 * A_pipe * L        # pocket = 2% of pipe volume
        gas = {"Vol": Vol0, "Vol0": Vol0, "k": 1.2, "Habs0": H0 + 10.3}
    t = 0.0
    head_valve, head_mid, times = [], [], []
    Hprofiles, snap_every = [], max(1, n_steps // 120)
    Hmax = -1e9
    for step in range(n_steps):
        H, V = moc_step(H, V, t, t_close, gas=gas)
        t += dt
        Hmax = max(Hmax, H[N])
        head_valve.append(H[N]); head_mid.append(H[N//2]); times.append(t)
        if step % snap_every == 0:
            Hprofiles.append(H.copy())
    return {
        "t": np.array(times), "Hv": np.array(head_valve),
        "Hm": np.array(head_mid), "Hprof": np.array(Hprofiles),
        "Hmax": Hmax, "label": label,
    }

rigid = run(t_close=0.0, gas_pocket=False, label="rigid (instant slam)")
gaspk = run(t_close=0.0, gas_pocket=True,  label="trapped gas pocket")
slow  = run(t_close=8.0 * T_period, gas_pocket=False, label="slow closure")

# ----------------------------------------------------------------------
# STEP 6 — Joukowsky check + report
# ----------------------------------------------------------------------
dH_joukowsky = a * V0 / g
peak_rigid = rigid["Hmax"] - H0
err = abs(peak_rigid - dH_joukowsky) / dH_joukowsky

if __name__ == "__main__":
    print(f"\n========= MP03 water-hammer report =========")
    print(f"Pipe/fluid   : L={L} m, a={a} m/s, V0={V0} m/s, H0={H0} m")
    print(f"MOC grid     : N={N}, dx={dx*1000:.1f} mm, dt={dt*1e3:.4f} ms")
    print(f"Wave period  : 4L/a = {T_period*1000:.2f} ms")
    print(f"Joukowsky dH : a*V0/g = {dH_joukowsky:.1f} m")
    print(f"Rigid peak   : {peak_rigid:.1f} m  (err {err*100:.2f}%)")
    print(f"Gas-pocket pk: {gaspk['Hmax']-H0:.1f} m above H0")
    print(f"Slow-close pk: {slow['Hmax']-H0:.1f} m above H0")
    print(f"============================================\n")
    np.savez(
        "mp03_results.npz",
        x=x, L=L, a=a, V0=V0, H0=H0, dH_joukowsky=dH_joukowsky,
        peak_rigid=peak_rigid, err_joukowsky=err, T_period=T_period,
        t_rigid=rigid["t"], Hv_rigid=rigid["Hv"], Hm_rigid=rigid["Hm"],
        Hprof_rigid=rigid["Hprof"],
        t_gas=gaspk["t"], Hv_gas=gaspk["Hv"], Hprof_gas=gaspk["Hprof"],
        t_slow=slow["t"], Hv_slow=slow["Hv"],
        Hmax_rigid=rigid["Hmax"], Hmax_gas=gaspk["Hmax"],
        Hmax_slow=slow["Hmax"],
    )
    print("Saved mp03_results.npz")
    assert err < 0.05, "Joukowsky validation FAILED"
    print(f"Joukowsky validation: PASSED ({err*100:.2f}% < 5%)")
