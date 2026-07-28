# Multiphase Flow From Scratch — Part 2
## Sharp interfaces: TVD limiters vs upwind smearing

**Status: GATE CLEARED.** All 9 scenes instantiate; 7 of 9 fully rendered at
-ql in sandbox; S1/S7 (3-D) smoke-tested deep into their animations with
zero errors. Worst-scheme mass conservation: **2.8e-15**.

## The numbers the episode is built on
| scheme | front 10–90% | mass err |
|---|---|---|
| upwind (Part 1) | 401 mm | 5.3e-16 |
| Lax–Wendroff | 200 mm + **wiggles (α: −0.18…1.18!)** | 3.5e-16 |
| minmod | 200 mm | 7.1e-16 |
| **van Leer (new series default)** | **150 mm** | 2.8e-15 |
| superbee | 75 mm | 1.7e-15 |

## Files
`mp02_tvd_limiters.py` (9 scenes) · `mp02_tvd_solver.py` (5 schemes = 5
one-line limiters, flux form) · `verify_mp02.py` (gate) · `mp02_results.npz`
· needs `cfd_common.py` from MP01 **in the same folder** (plus solver + npz —
the MP01 lesson).

## Render (local)
```bat
py -3.11 verify_mp02.py
py -3.11 -m manim -ql mp02_tvd_limiters.py MP02_S1_Hook
py -3.11 -m manim -qh mp02_tvd_limiters.py <SceneName>   :: never -qk
```
**3-D render cost warning:** S1/S7 draw ~40 opacity-graded slices per pipe ×
2 pipes with per-frame rebuilds. At -qh/60fps expect multi-hour renders.
Options, in order of preference: (a) `-qh --fps 30` for S1/S7 only (Resolve
conforms it; you upscale to 4K at delivery anyway), (b) drop N_BINS 40→28,
(c) `-qm` for the two 3-D scenes. 2-D scenes are cheap at full -qh.

## Human audit points
**NARR-REVIEW:** S1 hook energy · S3 Godunov statement paraphrase · S5 Sweby
wedge not shaded (add?) · S8 superbee caveat depth · S9 assumes the Part-2
poll is still open — rewrite if the result is known at record time.
**GEOM-TODO:** S1/S7 camera front-view + two-pipe depth sorting at -qh.

## Continuity hooks
- u = 1.207 m/s, C = 0.9, same pipe/slug train as MP01 (explicitly stated).
- The MP01 pinned-comment poll (drift-flux vs water hammer) resolves in S9.
- "van Leer is the series default from here on" — binds Part 3+.
