# Multiphase Flow From Scratch — Part 3
## Gas water hammer: when a slug train meets a slamming valve

**Status: GATE CLEARED.** All 9 scenes rendered at -ql in sandbox.
Joukowsky validation: **0.00% error** (solver peak = a·V₀/g exactly).

## The numbers the episode is built on
| scenario | peak head rise | meaning |
|---|---|---|
| rigid slam (instant) | **+148 m** | textbook Joukowsky a·V₀/g |
| trapped gas pocket (2% vol) | +29 m | cushioned 5× — **but rings/can amplify** |
| slow closure (8× wave period) | +5 m | the reliable fix |

Wave speed a = 1200 m/s · V₀ = 1.207 m/s (carried from Part 1) · H₀ = 50 m ·
MOC grid N=200, a·dt=dx exactly · wave period 4L/a = 33.3 ms.

## Physics step-up from Parts 1–2
MP01/MP02 transported ONE scalar (α) at fixed velocity. MP03 solves a
**coupled hyperbolic system** (head H + velocity V) by the **Method of
Characteristics** — PDEs collapse to add/subtract ODEs along dx/dt = ±a. The
multiphase hook is the trapped gas pocket as a polytropic accumulator.

## Files
`mp03_waterhammer.py` (9 scenes) · `mp03_waterhammer_solver.py` (MOC, 3
scenarios, Joukowsky check) · `verify_mp03.py` · `mp03_results.npz` · needs
`cfd_common.py` in the same folder (+ solver + npz — the standing rule).

## Render (local)
```bat
py -3.11 verify_mp03.py
py -3.11 -m manim -ql mp03_waterhammer.py MP03_S1_Hook
py -3.11 -m manim -qh mp03_waterhammer.py <SceneName>   :: never -qk
```
All 9 scenes are 2-D (no heavy 3-D this episode) → full -qh is cheap; S7
(wave movie) is the only per-frame-redraw scene and still light.

## A real bug worth telling on camera (S6 narration already nods to it)
The MOC friction term was first coded in the DISCHARGE convention
(R = f·dx/(2g·D·A²)) inside a VELOCITY-form solver → friction ~440 m/reach →
overflow to infinity. Fix: velocity-form R = f·dx/(2g·D) → 0.34 m over the
whole pipe. Clean "convention mismatch" story, same shape as MP01's ghost cell.

## Human audit points
**NARR-REVIEW:** S1 hook energy · S8 gas-pocket "amplify" caveat (real,
documented resonance phenomenon — keep it, it's the safety payload) · S9 Part-4
poll options (column separation vs surge tank) — confirm before recording.
**GEOM-TODO:** S4 x–t characteristic diagram — the ±slopes are schematic
(slope drawn as 0.5, not literal 1/a); confirm that reads OK at -qh.

## Continuity
- Same pipe & V₀ as Parts 1–2, stated on screen.
- S9 opens the Part-4 poll; S8's "gas is a gamble, not a safety device" is the
  Failure-Mode-adjacent hook for cross-promotion.
