"""Models and settings: ModelSpec, the MODELS table and Config (every option you'd normally tweak)."""
from dataclasses import dataclass
from dataclasses import field

import models
import shapes


# === MODELS

@dataclass
class ModelSpec:
    factory: callable          # factory(**params) -> (f, g)
    params: dict               # default kinetic parameters
    guess: tuple = (1.0, 1.0)  # starting point for the steady-state solver
    phase_range: tuple = ((0.01, 3), (0.01, 3))  # (u_range, v_range) for the no-diffusion phase plane
    param_plane: tuple = None  # (x_param, x_range, y_param, y_range) for the parameter-plane map
    pattern_sweep: tuple = None  # (param, values) swept in cell 13 to watch the pattern type change
    diffusion: tuple = None    # fixed (Du, Dv) for models that aren't designed from a target mode (e.g. bistable)
    start: str = 'stable'      # 'stable': noise around a stable fixed point (Turing)
                               # 'saddle': noise around the saddle between two stable states (bistable domains)
    seed_patch: tuple = None   # (u, v) inside a seeded patch when start_seed's amplitude is None
    behaviour_map: tuple = None  # (x_param, x_values, y_param, y_values) simulated in cell 16
    map_seeded: bool = True    # cell 16 start: True -> a seeded patch, sorted by what the patch does (Gray-Scott);
                               # False -> your own start and Du, Dv, sorted into still / in step / waves / spirals
    bifurcation: tuple = None  # (param, (lo, hi)) swept in cell 8b; None -> param_plane's first parameter
    bifurcation_plane: tuple = None  # (x_param, x_range, y_param, y_range) mapped in cell 8c
    plane_range: tuple = None  # (u_range, v_range) searched for fixed points in the two-parameter maps (8c, 8e) when
                               # they reach further than the phase plane shows; None -> phase_range
    hopf: tuple = None         # (residual(**params), formula): analytic Hopf condition, residual = 0 there and > 0 where
                               # the fixed point oscillates; checked against the numerical one in cells 8b-8c
    equations: tuple = ('f(u, v)', 'g(u, v)')  # (f, g) as text, printed by setup with the parameter values filled in

MODELS = {
    # f = a u + b v + c,  g = d u + e v + w   (steady state at 0, saturates via clipping)
    'linear': ModelSpec(models.linear,
                        dict(a=49.373, b=-82.998, c=0, d=61.178, e=-93.445, w=0), guess=(0.0, 0.0),
                        phase_range=((-2, 2), (-2, 2)), equations=('a u + b v + c', 'd u + e v + w')),
    # f = a - u + u²v,  g = b - u²v
    'schnakenberg': ModelSpec(models.schnakenberg, dict(a=0.1, b=0.9),
                              param_plane=('a', (0.0, 1.0), 'b', (0.0, 2.0)),
                              bifurcation=('b', (0.3, 1.5)),  # Hopf at b ≈ 0.78 (a = 0.1)
                              bifurcation_plane=('b', (0.3, 1.5), 'a', (0.0, 0.4)),
                              # one fixed point (a+b, b/(a+b)²) with det J = (a+b)² > 0, so it never folds; the only
                              # bifurcation is a Hopf where tr J = (b-a)/(a+b) - (a+b)² = 0, frequency ω = a+b there
                              hopf=(lambda a, b: b - a - (a + b) ** 3, 'b − a = (a + b)³'),
                              equations=('a − u + u²v', 'b − u²v')),
    # f = a - b u + u²/v,  g = u² - c v
    'gierer_meinhardt': ModelSpec(models.geirer_meinhardt, dict(a=0.1, b=1.0, c=0.9),
                                  param_plane=('a', (0.0, 1.0), 'c', (0.05, 2.0)),
                                  equations=('a − b u + u²/v', 'u² − c v')),
    # f = η(u + a v - C u v - u v²),  g = η(b v + h u + C u v + u v²)
    # C is the only quadratic term: C = 0 -> stripes, increasing C -> spots (Barrio et al. 1999)
    'bvam': ModelSpec(models.bvam, dict(eta=1.0, a=1.112, b=-1.01, h=-1.0, C=0.0), guess=(0.0, 0.0),
                      phase_range=((-1, 1), (-1, 1)), param_plane=('b', (-1.5, -0.8), 'a', (0.8, 1.6)),
                      pattern_sweep=('C', (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)),
                      equations=('eta (u + a v − C u v − u v²)', 'eta (b v + h u + C u v + u v²)')),
    # f = u - u³ - v,  g = ε(u - b v - a)   bistable, NOT Turing: both stable states have fu < 0.
    # Nodes fall to either side of the saddle; the fast inhibitor (Dv >> Du) stops the domains coarsening.
    # The pattern depends on where you start, not just the kinetics: starting exactly at the saddle
    # gives a labyrinth, a small start_offset towards one state gives spots of the other, a larger
    # one (|offset| >~ 0.015) sends the whole domain to one state. Set Dv = 0 to watch domains coarsen.
    'fitzhugh_nagumo': ModelSpec(models.fitzhugh_nagumo, dict(eps=0.5, b=2.0, a=0.0), guess=(0.0, 0.0),
                                 phase_range=((-1.5, 1.5), (-1, 1)), diffusion=(0.1, 2.0), start='saddle',
                                 pattern_sweep=('start_offset', (-0.01, -0.005, -0.0025, 0.0, 0.0025, 0.005, 0.01)),
                                 bifurcation=('a', (-0.5, 0.5)),  # two folds at a ≈ ±0.27 (b = 2)
                                 bifurcation_plane=('b', (-2.5, 3.6), 'a', (-1.75, 1.75)),  # cusp at b = 1, a = 0
                                 # as b -> 0 from below two fixed points run off to infinity, so search wider
                                 plane_range=((-4, 4), (-60, 60)),
                                 behaviour_map=('b', (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0),
                                                'a', (-0.6, -0.3, 0.0, 0.3, 0.6)), map_seeded=False,
                                 equations=('u − u³ − v', 'eps (u − b v − a)')),
    # f = u²v - (a+b)u,  g = -u²v + a(1 - v)   Gray-Scott: a = feed F, b = kill k. NOT Turing: the only
    # fixed point (u, v) = (0, 1) is stable to every mode. A seeded patch of autocatalyst grows, its
    # middle starves of substrate, and it splits - spots keep dividing until they fill the domain.
    # Diffusion is Pearson's (Dv = 2 Du) scaled to the 8-neighbour graph. Slow: needs T ~ 4000 with dt = 1.
    # a = 0.03, b = 0.062 divides steadily; a = 0.025, b = 0.06 is close to the oscillatory regime (spots
    # breathe and some die), a = 0.03, b = 0.06 grows worms instead of spots.
    'gray_scott': ModelSpec(models.gray_scott, dict(a=0.03, b=0.062), guess=(0.0, 1.0),
                            phase_range=((0, 0.6), (0, 1.1)), diffusion=(0.035, 0.07), seed_patch=(0.25, 0.5),
                            pattern_sweep=('b', (0.056, 0.058, 0.060, 0.062, 0.064, 0.066)),
                            behaviour_map=('b', (0.045, 0.05, 0.055, 0.06, 0.065, 0.07),
                                           'a', (0.01, 0.02, 0.03, 0.04, 0.05, 0.06)),
                            bifurcation=('b', (0.03, 0.08)),  # fold at b = √a/2 - a ≈ 0.0566 (a = 0.03)
                            equations=('u²v − (a + b) u', '−u²v + a (1 − v)')),
}


# === CONFIG

@dataclass
class Config:
    model: str = 'fitzhugh_nagumo'
    model_params: dict = field(default_factory=dict)  # overrides MODELS[model].params
    # pattern design (used when Du, Dv are None)
    target_mode: float = -2    # Λ_m: more negative -> shorter wavelength
    target_growth: float = 0.1   # λ_m: must be below the model's maximum (an error says if not)
    Du: float = None
    Dv: float = None
    # network / domain
    grid_size: int = 10
    threshold: float = 1      # connection radius: 1.1 -> 4 neighbours, 1.5/1.6 -> 8, 2.1 -> 12
    shape: callable = shapes.grid_check
    # irregularities (an imperfect swarm) - all 0 -> regular lattice
    position_jitter: float = 0.0   # std of random node displacement (grid spacings); links then use the moved positions
    missing_nodes: float = 0.0     # fraction of nodes removed at random (holes / dead robots)
    edge_dropout: float = 0.0      # fraction of links removed at random (failed communication)
    network_seed: int = 20          # same seed -> same irregular network in every run and sweep
    # integration
    T: float = 4000              # None -> 20 e-folds of the predicted growth rate
    dt: float = 1                # 'auto' -> half the forward-Euler stability limit for this network and Du, Dv,
                                 # chosen again for every new design (sweeps) and printed each time
    auto_dt: bool = False        # set from dt='auto' - no need to touch
    initial_noise: float = 0.01   # std of random perturbation around the steady state
    start_offset: float = 0.0     # uniform shift of the initial u (biases a bistable start towards one state)
    allow_oscillatory: bool = True  # True: start at the steady state even if it is an unstable spiral, so the
                                     # modes near Λ = 0 (complex, oscillatory) grow - Hopf / wave instabilities.
                                     # False: swap to a stable fixed point, or stop if there is none
    start_seed: tuple = (1, 4, shapes.heart_outline_check)  # needs the ': tuple' to be a Config field
                                  # (radius, amplitude): instead of noise, a uniform state with a disc of raised u
                                  # in the centre. amplitude None -> 0.5·max(|u0|, 1), or for bistable models
                                  # the low stable state with a disc of the high one. See cell 14.
                                  # Optional 3rd entry: a shape from shapes.py instead of a disc, e.g.
                                  # (12, None, shapes.heart_outline_check) - radius is then half its width.
    seed_centre: tuple = None     # (x, y) grid position of the seed, None -> middle of the grid. Needed for
                                  # domains with a hole there (shapes.ring_check, shapes.horseshoe_check)
    limits: tuple = None         # (u_min, u_max, v_min, v_max) clipping, None -> ±65504
    seed: int = 0
    n_repeats: int = 10          # seeds for the robustness check (cell 11)
    sweep_modes: tuple = (-0.5, -1, -1.5, -2, -3, -4, -5)  # target Λ_m values for the sweep (cell 12)
    sweep_repeats: int = 5       # seeds per target in the sweep
    n_snapshots: int = 6
    n_frames: int = 150          # frames in the animation (cell 15), spread evenly over the run
    animation_window: tuple = None  # (t_start, t_end) to animate only part of the run, None -> whole run.
                                    # Aim for ~20 frames per oscillation: (t_end - t_start) / n_frames ≈ period / 20
    frame_spacing: object = 'even'  # how the n_frames are spread over the window: 'even'; 'log' -> bunched at the start,
                                    # thinning out as the pattern settles; or a number p: frame k at fraction (k/n)^p
                                    # of the window (p > 1 -> more early frames, e.g. 2 or 3; p = 1 is 'even')
    animation_fps: int = 20      # playback speed: lower -> slower, easier to follow
    animation_path: str = "animation.mp4"   # e.g. 'pattern.mp4' or 'pattern.gif' to save it; None -> only show inline
    sample_nodes: int = 6        # nodes whose u(t) is traced in cell 15, picked from the centre out to the edge
    cut_nodes: int = 00           # > 0: after the main run, remove this many robots at the bottom of the ring and
                                 # keep running (ring -> horseshoe, cell 15b). 1 opens a one-wide ring.
    cut_T: float = None          # how long to run after the cut, None -> same as T

    def __post_init__(self):
        if self.dt == 'auto':  # chosen in check_timestep once Du, Dv and the network are known
            self.auto_dt, self.dt = True, None
        if self.model_params is None:  # None -> the MODELS defaults
            self.model_params = {}
