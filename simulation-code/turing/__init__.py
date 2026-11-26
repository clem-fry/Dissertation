"""Turing patterns on robot networks: the functions behind run_turing.py, importable from any script in
simulation-code.

    import shapes
    from turing import Config, setup, show_bifurcation, show_dashboard

    s = setup(Config(model='schnakenberg', shape=shapes.ring_line_check, grid_size=10, T=None, dt='auto'))
    show_bifurcation(s)    # no simulation needed
    show_dashboard(s)      # runs the main simulation first (once), then reuses it

setup(cfg) returns a Study (s.cfg, s.model, s.diffusion, s.net, s.sim, s.res, ...). Every show_* function takes it,
prints what the old run_turing.py cell printed, draws its figure and returns its results.

Modules (numbers = the old run_turing.py cells), for the lower-level functions, e.g. from turing.core import run:
    config           ModelSpec, MODELS, Config
    core             1-5    steady state, Du/Dv design, network, linear stability, simulate, analyse
    study                   setup, Study
    dashboard        6-7    show_summary, show_dashboard, show_dispersion
    connectivity     7b     show_connectivity
    bifurcation      8-8e   show_phase_plane, show_bifurcation, show_bifurcation_plane, show_turing_bifurcation,
                            show_dispersion_params
    analytic         8h     show_analytic_sketch (FitzHugh-Nagumo regions from formulas, no simulation)
    outcome          8f-8g  show_outcome_map, show_outcome_breakdown, show_diffusion_plane (what the network does, theory lines on top)
    parameter_plane  9-10   show_parameter_plane
    experiments      11-16  show_repeats, show_target_sweep, show_pattern_sweep, show_seeded, show_cut_ring,
                            show_behaviour_map
    animate          15     show_node_experience, show_animation, show_kymograph
    led              15     show_on_led (send the animation to the LED board, sender.py)
    surfaces                3D networks: cylinder, torus, sphere, lattice, setup_3d, show_surface, show_modes_3d,
                            show_summary_3d, show_growth_3d, show_pattern_bifurcation_3d,
                            show_pattern_phase_plane_3d (driver: run_turing_3d.py)

Editing a module while working in the VS Code interactive window: run turing.reload(), then `from turing import *`.
"""
import importlib
import sys

import matplotlib.pyplot as plt

from .config import Config, ModelSpec, MODELS
from .study import Study, setup
from .dashboard import show_summary, show_dashboard, show_dispersion
from .connectivity import show_connectivity
from .bifurcation import (show_phase_plane, show_bifurcation, show_bifurcation_plane, show_turing_bifurcation,
                          show_dispersion_params)
from .outcome import show_outcome_map, show_outcome_breakdown, show_diffusion_plane
from .analytic import show_analytic_sketch
from .parameter_plane import show_parameter_plane
from .experiments import (show_repeats, show_target_sweep, show_pattern_sweep, show_seeded, show_cut_ring,
                          show_behaviour_map)
from .animate import show_node_experience, show_animation, show_kymograph
from .led import show_on_led
from .surfaces import (Study3D, setup_3d, cylinder, torus, sphere, lattice, show_surface, show_modes_3d,
                       show_summary_3d, show_growth_3d, show_pattern_bifurcation_3d, show_pattern_phase_plane_3d)

plt.rcParams.update({'font.size': 11})  # plots.py (imported by analysis) sets this to 20

__all__ = ['Config', 'ModelSpec', 'MODELS', 'Study', 'setup',
           'show_summary', 'show_dashboard', 'show_dispersion', 'show_connectivity',
           'show_phase_plane', 'show_bifurcation', 'show_bifurcation_plane', 'show_turing_bifurcation',
           'show_dispersion_params', 'show_outcome_map', 'show_outcome_breakdown', 'show_diffusion_plane',
           'show_analytic_sketch',
           'show_parameter_plane', 'show_repeats', 'show_target_sweep', 'show_pattern_sweep', 'show_seeded',
           'show_cut_ring', 'show_behaviour_map', 'show_node_experience', 'show_animation', 'show_kymograph',
           'show_on_led',
           'Study3D', 'setup_3d', 'cylinder', 'torus', 'sphere', 'lattice', 'show_surface', 'show_modes_3d',
           'show_summary_3d', 'show_growth_3d', 'show_pattern_bifurcation_3d', 'show_pattern_phase_plane_3d']

_HELPERS = ('simulation', 'models', 'parameters', 'analysis', 'shapes', 'sender')
_MODULES = ('config', 'core', 'study', 'dashboard', 'connectivity', 'bifurcation', 'outcome', 'analytic', 'parameter_plane',
            'experiments', 'animate', 'led', 'surfaces')


def reload():
    """Pick up edits to turing/ and the helper modules (models.py, ...) without restarting Python."""
    for name in _HELPERS:
        if name in sys.modules:
            importlib.reload(sys.modules[name])
    for name in _MODULES:  # dependency order: config first
        full = f'{__name__}.{name}'  # import_module for modules added since the first import
        importlib.reload(sys.modules[full]) if full in sys.modules else importlib.import_module(full)
    importlib.reload(sys.modules[__name__])
