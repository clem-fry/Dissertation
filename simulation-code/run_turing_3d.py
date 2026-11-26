# Stationary Turing patterns on 3D robot networks: a ring stacked into a cylinder, a torus, a sphere, a cube.
# Same models and Config as run_turing.py; only the network is 3D. The functions live in turing/surfaces.py.
#%% IMPORTS
import numpy as np
import turing
turing.reload()  # picks up edits to turing/ without restarting
from turing import *

#%% CONFIG
cfg = Config(
    model='fitzhugh_nagumo',        # any model in turing.MODELS
    model_params={},             # e.g. {'a': 0.1, 'b': 0.9}; {} -> the defaults
    Du=None, Dv=None,            # None -> designed so mode Λ = target_mode grows at target_growth
    target_mode=-2,              # Λ_m: more negative -> shorter wavelength (more stripes / spots)
    target_growth=0.1,
    T=None,                      # None -> 20 growth times; the cube needs longer (e.g. T=800)
    dt='auto',
    initial_noise=0.01,
    seed=0,                      # change it for a different (equally likely) arrangement of the same pattern
    start_seed=None,             # seeded patches are 2D-only: 3D runs always start from noise
)

cfg = Config(model='schnakenberg', model_params={}, Du=None, Dv=None,
             target_mode=-0.6, target_growth=0.02, T=3000, dt='auto',
             initial_noise=0.01, seed=0, start_seed=None)

# The robot network (neighbours are about 1 apart on every shape):
# surface = cylinder(n_ring=10, n_layers=20)   
# surface = cylinder(n_ring=16, n_layers=24)

    # a ring of 8 robots stacked 6 high
surface = torus(n_ring=8, n_tube=12)         # cylinder with its ends joined: every robot has 4 neighbours
# surface = sphere(n=100)                      # robots spread evenly over a sphere, ~6 neighbours each
# surface = lattice(nx=6, ny=6, nz=6)          # a solid block, 6 face neighbours each (set T=800)

#%% SETUP: equations, which modes grow, and what they look like
s = setup_3d(cfg, surface)
show_summary_3d(s)
show_modes_3d(s, n=4)

#%% RUN: the final pattern on the shape (drag to rotate) and laid flat
s.simulate()
show_summary_3d(s)
show_surface(s)
show_growth_3d(s)   # lines going flat = the pattern is stationary

#%% PHASE PLANE: the reaction alone (no diffusion), then where each robot of the run ends up on it
show_phase_plane(s)              # nullclines, flow, fixed points (● stable, ○ unstable)
show_pattern_phase_plane_3d(s)   # robots in a Turing pattern spread out along the nullclines either side of x

#%% BIFURCATION: what linear theory says as the model's parameter changes (no simulation, quick)
show_bifurcation(s)              # fixed points & limit cycle against the parameter (Schnakenberg: b)
show_bifurcation_plane(s)        # the same across two parameters (Schnakenberg: b and a), with the Hopf curve
show_turing_bifurcation(s)       # with diffusion: where a network mode becomes unstable (Turing / Hopf points)

#%% BIFURCATION -> PATTERNS: run the network at several parameter values (Du, Dv kept as above) and show,
# against the parameter: the pattern's size, the growth rates, the final pattern and each run's phase plane.
# One run per value, so this takes a while (e.g. ~40 s for 7 values on 200 robots at T=2000).
runs, _ = show_pattern_bifurcation_3d(s)                 # the model's own parameter and range (Schnakenberg b, 0.3-1.5)
# runs, _ = show_pattern_bifurcation_3d(s, 'b', np.linspace(0.6, 1.1, 6))   # zoom in on the Turing point
# runs, _ = show_pattern_bifurcation_3d(s, 'a', np.linspace(0.0, 0.3, 6))   # or any other model parameter
# runs, _ = show_pattern_bifurcation_3d(s, T=1000)                         # shorter runs, faster

# %%
