#%%
"""
Turing pattern pipeline: choose model -> design parameters -> simulate (vectorised) -> show & analyse.

Run top to bottom (`python run_turing.py`) or cell by cell in VS Code. The functions live in turing/ (see
turing/__init__.py); this file only picks a Config and what to look at, so comment out the show_* lines you don't
want, or copy this file to start a new study. Settings that aren't in Config (e.g. which networks the connectivity
cell compares) are arguments of the show_* functions, with their defaults and explanations in turing/<module>.py.

Works for any two-species reaction-diffusion model
    du/dt = f(u, v) + Du * L u
    dv/dt = g(u, v) + Dv * L v
where L = A - D is the graph Laplacian of the node network (eigenvalues Λ <= 0).
The steady state and Jacobian are found numerically, so nothing below assumes linear kinetics.

Rather than picking Du, Dv by hand you can pick *what the pattern should do*:
    target_mode   Λ_m : Laplacian eigenvalue that grows fastest (sets the wavelength, ~2π/√-Λ_m)
    target_growth λ_m : how fast that mode grows
and Du, Dv are solved for with parameters.py. Set Du/Dv in the config to skip this.

ADDING A NEW MODEL
    1. Write a factory in models.py that takes parameters and returns (f, g), e.g.
           def brusselator(a, b):
               def f(u, v): return a - (b + 1)*u + u**2*v
               def g(u, v): return b*u - u**2*v
               return f, g
    2. Add an entry to MODELS in turing/config.py with default parameters and a guess for the steady state.
    3. Set cfg.model = 'brusselator'.
"""
import shapes
import turing

turing.reload()  # picks up edits to turing/ (and models.py, ...) when re-running cells
from turing import *

#%% CONFIG (every option, with explanations: turing/config.py)

# oscillating Gray-Scott on a 10×10 grid: diffusion scaled ×0.15 so the breathing pattern fits, and a small
# seed (radius 3) so the domain doesn't tip into the uniform red state. Narrow window - see notes in MODELS.
# cfg = Config(model='gray_scott', model_params={'a': 0.02, 'b': 0.05},
#              Du=0.035*0.4, Dv=0.07*0.4, grid_size=30, start_seed=(3, None), T=10000, dt=1.0,
#              animation_window=(4000, 6000), n_frames=200, animation_fps=15)

# Schnakenberg Turing spots on a ring / horseshoe: starts from noise, so no seed (start_seed=None).
# target_mode -1 -> spots ~6 nodes apart, 2-3 across the band; -2.5 shrinks them to single nodes (too fine).
# cfg = Config(model='schnakenberg', shape=shapes.ring_check, grid_size=40, threshold=1.6, target_mode=-1.0,
#              start_seed=None, T=None, dt=0.005)
# Ring one robot wide (108 robots on a 40 grid): threshold = robots linked each side along the loop (whole
# numbers only: 1.1-1.9 -> 1). Spots are 1 robot wide, ~8 apart; target_mode=-0.3 -> ~2 wide, further apart.

# EVERY OPTION (defaults and longer explanations: turing/config.py). Per-cell settings that aren't here are
# arguments of the show_* functions below, e.g. show_connectivity(s, nodes=5).
# cfg = Config(
#     # --- model: 'schnakenberg', 'gierer_meinhardt', 'bvam', 'fitzhugh_nagumo', 'gray_scott', 'linear'
#     model='schnakenberg',
#     model_params={'a': 0.1, 'b': 0.5},  # kinetic parameters; any left out take the MODELS default (a typo
#                                            # stops setup with the real names):
#                                            #   schnakenberg a, b | gierer_meinhardt a, b, c | bvam eta, a, b, h, C
#                                            #   fitzhugh_nagumo eps, b, a (e.g. {'eps': 0.5, 'b': 2.0, 'a': 0.0})
#                                            #   gray_scott a (feed), b (kill) | linear a, b, c, d, e, w

#     # --- diffusion: give Du and Dv, or leave them None to design them from the target below
#     #     (fitzhugh_nagumo and gray_scott use the fixed MODELS[...].diffusion when None)
#     Du=0.01,
#     Dv=0.01,
#     target_mode=-2,           # Λ_m that should grow fastest: more negative -> shorter wavelength (~2π/√-Λ_m)
#     target_growth=0.5,        # λ_m: how fast it grows (an error says if it's above the model's maximum)
#     allow_oscillatory=True,   # True: start at the steady state even if it's an unstable spiral (Hopf / waves);
#                               # False: switch to a stable fixed point, or stop if there is none

#     # --- network / domain
#     shape=shapes.ring_line_check,  # grid_check, small_grid_check, circle_outline_check, heart_outline_check,
#                                    # triangle_outline_check, ring_check, horseshoe_check, ring_line_check,
#                                    # horseshoe_line_check, line_check, point_number (see shapes.py)
#     grid_size=6,             # side of the square grid the shape is cut from (ring_line_check: 40 -> 108 robots)
#     threshold=1,              # link radius: 1.1 -> 4 neighbours, 1.5 -> 8, 2.1 -> 12; one-wide rings / horseshoes:
#                               # robots linked each side along the line (1.1-1.9 -> 1, 2.1 -> 2)
#     position_jitter=0.0,      # std of random robot displacement (grid spacings); links use the moved positions
#     missing_nodes=0.0,        # fraction of robots removed at random
#     edge_dropout=0.0,         # fraction of links removed at random (failed communication)
#     network_seed=20,          # random seed for the three irregularities above

#     # --- start
#     initial_noise=0.01,       # std of the random noise added to the steady state
#     start_offset=0.0,         # uniform shift of u at the start (tips a bistable start towards one state)
#     start_seed= None, #(2, None),     # (radius, amplitude[, shape]): a patch of raised u instead of noise, e.g. (3, None);
#                               # amplitude None -> automatic. Gray-Scott needs one: its uniform state is stable
#     seed_centre= None, #(21, 1),      # (x, y) of the patch, None -> middle of the grid (move it off a ring's hole);
#                               # (21, 1) = bottom of the 40-grid ring
#     seed=0,                   # random seed for the noise

#     # --- run
#     T=3000,                   # run length; None -> 20 growth times of the fastest mode (no use for Gray-Scott)
#     dt='auto',                     # time step; 'auto' -> half the stability limit (printed)
#     limits=None,              # (u_min, u_max, v_min, v_max) to clip the state, None -> no clipping

#     # --- extra experiments
#     n_repeats=10,             # seeds in the robustness check (show_repeats)
#     sweep_modes=(-0.5, -1, -1.5, -2, -3, -4, -5),  # target Λ_m values in show_target_sweep
#     sweep_repeats=5,          # seeds per value in show_target_sweep / show_pattern_sweep
#     cut_nodes=0,              # > 0: after the main run, remove this many robots at the bottom of the ring
#                               # and keep running (show_cut_ring: ring -> horseshoe)
#     cut_T=None,               # run time after the cut, None -> T

#     # --- plots and animation
#     n_snapshots=6,            # pattern snapshots across the top of the dashboard
#     n_frames=150,             # animation frames, spread over the run
#     animation_window=(2900, 3000),  # (t_start, t_end) to animate only part of the run; aim for ~20 frames per
#                                     # period (here period 12.5 -> 150 frames over 100 = 19 per period)
#     animation_fps=20,         # playback speed
#     animation_path='animation.mp4',  # where to save it ('.mp4' or '.gif'), None -> only show it
#     sample_nodes=6,           # robots whose u(t) is traced in the animation
# )


# OSCILLATIONS ON A SMALL RING (12 robots, Schnakenberg b = 0.5: every robot is an oscillator on its own).
# What happens is set by Du and the ratio Dv/Du (see show_kymograph):
#   Dv/Du below ~10            a pulse travels round the ring (weak coupling, Du ~0.001-0.01)
#   Dv/Du ~10-40               all robots flash in step
#   Dv/Du just past that       breathing Turing pattern: frozen high/low robots, some high spots keep pulsing,
#                              often in antiphase pairs or alternating tall/short beats (depends on the start: try seed)
#   Dv/Du larger               oscillation dies, the ring freezes into a still high/low pattern
# Travelling pulse:
# cfg = Config(model='schnakenberg', model_params={'a': 0.1, 'b': 0.5}, Du=0.01, Dv=0.01,
#              shape=shapes.ring_line_check, grid_size=6, start_seed=None, T=1000, dt='auto',
#              animation_window=(900, 1000), cut_nodes=0)
# Breathing spots in antiphase (seed=1; seed=2 gives alternating tall/short beats, seed=0 freezes completely):
# cfg = Config(model='schnakenberg', model_params={'a': 0.1, 'b': 0.5}, Du=0.01, Dv=0.221, seed=1, initial_noise=0.1,
#              shape=shapes.ring_line_check, grid_size=6, start_seed=None, T=1000, dt='auto',
#              animation_window=(850, 1000), cut_nodes=0)
# Pulsing pairs next to frozen robots (seed=2):
# cfg = Config(model='schnakenberg', model_params={'a': 0.1, 'b': 0.5}, Du=0.003, Dv=0.147, seed=2, initial_noise=0.1,
#              shape=shapes.ring_line_check, grid_size=6, start_seed=None, T=6000, dt='auto',
#              animation_window=(5850, 6000), cut_nodes=0)

# FITZHUGH-NAGUMO LABYRINTH on a 20×20 grid (400 robots, 4 neighbours each).
# Bistable (b > 1): every robot falls to high or low u, and the fast inhibitor (Dv = 20 Du) stops the domains
# merging, so they freeze into stripes ~3 robots wide. Settled by T ~300.
#   Du: sets the stripe width. 0.05 -> single-robot speckle, 0.2 -> ~3 robots, 0.3+ -> only 2 stripes fit on 20×20
#   a: tilts towards one state. 0 -> half red / half blue, -0.2 -> thinner red stripes (30% red);
#       |a| > 0.27 -> only one stable state left (setup stops: not bistable)
#   threshold must be > 1 (1.1): at exactly 1 no robots are linked and each one decides on its own



cfg = Config(model='fitzhugh_nagumo', model_params={'eps': 0.1, 'b': 0.5, 'a': 0.0}, Du=0.2, Dv=4.0,
             shape=shapes.grid_check, grid_size=20, threshold=1.1, start_seed=None, initial_noise=0.01, seed=0,
             T=500, dt='auto', animation_window=None, cut_nodes=0)



# cfg = Config(model='schnakenberg', shape=shapes.horseshoe_line_check, grid_size=40, target_mode=-1.0,
#              start_seed=None, T=None, dt=0.005)  # open chain, two free ends
# cfg = Config(model='schnakenberg', shape=shapes.horseshoe_check, grid_size=40, threshold=1.6, target_mode=-1.0,
#              start_seed=None, T=None, dt=0.005)

# Oscillatory: b = 0.5 makes the steady state an unstable spiral, so modes near Λ = 0 oscillate and grow.
# Du = Dv: no Turing instability -> rotating waves, every node oscillates with period ≈ 12.4.
# cfg = Config(model='schnakenberg', model_params={'a': 0.1, 'b': 0.5}, allow_oscillatory=True, Du=0.1, Dv=0.1,
#              grid_size=30, threshold=1.6, start_seed=None, T=150, dt=0.005, animation_window=(100, 150))
# Same on the one-wide ring (108 robots): 45 oscillatory modes grow -> waves travel round the loop.
# cfg = Config(model='schnakenberg', model_params={'a': 0.1, 'b': 0.5}, allow_oscillatory=True, Du=0.1, Dv=0.1,
#              shape=shapes.ring_line_check, grid_size=40, start_seed=None, T=150, dt=0.003, animation_window=(100, 150))
# Designed Du, Dv (Dv/Du ≈ 76) instead: Turing-Hopf - stationary modes grow faster (0.5 vs 0.15), spots win.
# cfg = Config(model='schnakenberg', model_params={'a': 0.1, 'b': 0.5}, allow_oscillatory=True, target_mode=-1.0,
#              grid_size=30, threshold=1.6, start_seed=None, T=None, dt=0.005)

#%% SETUP: steady state, Du/Dv, network and linear stability - no simulation yet (old cells 1-3)
s = setup(cfg)

#%% MAIN RUN: simulate, summary, dashboard, dispersion relation (old cells 4-7)
s.simulate()
show_summary(s)
show_dashboard(s)
#show_dispersion(s)  # on its own, e.g. for a report: show_dispersion(s).savefig('dispersion.png', dpi=200)

#%% 7b. CONNECTIVITY: small networks on the dispersion relation
# e.g. show_connectivity(s, nodes=5, one_mode=False) or graphs=None for rings / lines of each reach
show_connectivity(s)

#%% 8. PHASE PLANE AND BIFURCATIONS (no simulation needed)
show_phase_plane(s)
show_bifurcation(s)          # fixed points and limit cycles against MODELS[...].bifurcation
show_bifurcation_plane(s, show_current=True)    # two parameters, MODELS[...].bifurcation_plane
# show_bifurcation_plane(s, motion=True, motion_points=13, motion_range=((-1, 3), (-0.6, 0.6)))  # + markers: what your
#     network actually does at each point (divergent / uniform / still / in step / waves / spirals), ~1 min
# What the NETWORK does across parameter space (fill = simulations, lines = theory; ~4 min each, smaller points first):
# show_outcome_map(s, points=14, seeds=2, motion_range=((-1.2, 2.2), (-1.4, 1.4)))  # the plane above, filled by outcome
# show_diffusion_plane(s, points=(12, 9), seeds=2)  # x = first bifurcation_plane parameter, y = Dv/Du (Du fixed)
# show_analytic_sketch(s)  # FitzHugh-Nagumo: the same regions from formulas, a few seconds (see turing/analytic.py)
# o = show_outcome_map(s, points=14, seeds=2, motion_range=((-1.2, 2.2), (-1.4, 1.4))); show_analytic_sketch(s, outcome=o)
# show_outcome_breakdown(o)  # one map per behaviour: the fraction of random starts that ended in it
show_turing_bifurcation(s)   # the same sweep with diffusion on this network
show_dispersion_params(s)    # dispersion relation across MODELS[...].bifurcation_plane (or pass x=('b', (-2, 2)), y=...)

#%% 9-10. PARAMETER PLANE: where the kinetics, and this network, can pattern
# show_parameter_plane(s)

#%% 11. ROBUSTNESS: repeat with different random initial conditions
# show_repeats(s)

#%% 12. SWEEP: target mode vs the mode that actually wins (slow)
# show_target_sweep(s)

#%% 13. PATTERN TYPE: sweep MODELS[...].pattern_sweep (slow)
# show_pattern_sweep(s)

#%% 14. SEEDED START: inject a patch and watch it develop
show_seeded(s, plot=False)

#%% 15. NODE EXPERIENCE AND ANIMATION
# show_kymograph(s)  # every robot's u against time, last few cycles: diagonal stripes = a wave going round
experience, samples, _ = show_node_experience(s, plot=False)
pattern_animation = show_animation(s, experience, samples)  # keep a reference, or the animation stops
show_on_led(s, brightness=0.5)  # same frames on the LED board (u left, v right); skipped with a note if it isn't plugged in
# show_on_led(s, brightness=0.5, full_board=True)  # its own run on a 64×32 rectangle (one node per LED), u only;
#     add cycles=3 for oscillating patterns. Uses your model, Du, Dv, threshold, start, T, dt - not shape/grid_size

#%% 15b. CUT THE RING (cfg.cut_nodes > 0)
if s.cfg.cut_nodes > 0:
    show_cut_ring(s)

#%% 16. BEHAVIOUR MAP (MODELS[...].behaviour_map, slow)
show_behaviour_map(s)

# %%
