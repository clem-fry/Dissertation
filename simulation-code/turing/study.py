"""setup(cfg) -> Study: the model, Du/Dv and network for one Config (old cells 1-3), which every show_* function
takes. The main simulation runs only when something needs it (s.simulate(), or any show_* that uses the run)."""
import re
from dataclasses import dataclass, replace

import numpy as np

from .config import Config, MODELS
from .core import (analyse, build_model, build_network, check_timestep, design_diffusion, growth_rates,
                   mode_eigenvalues, predict_behaviour, run, seed_background)


@dataclass
class Study:
    cfg: Config
    model: dict          # steady state, Jacobian, f, g (cell 1)
    diffusion: dict      # Du, Dv (cell 2)
    net: dict            # positions, Laplacian, eigenvalues, initial state (cell 3)
    growth: np.ndarray   # growth rate of each network mode
    leading: np.ndarray  # leading eigenvalue λ of each network mode (complex)
    prediction: str      # what linear theory says will happen
    n_steps: int
    sim: dict = None     # main run (cell 4), filled by simulate()
    res: dict = None     # its analysis (cell 5)

    def simulate(self):
        """Run the main simulation and analyse it. Returns the study, so s = setup(cfg).simulate() works."""
        self.sim = run(self.cfg, self.model, self.diffusion, self.net, self.n_steps)
        self.res = analyse(self.cfg, self.model, self.net, self.sim, self.growth)
        return self

    def simulated(self):
        """The study with its main run done - runs it first if it hasn't been."""
        return self if self.sim is not None else self.simulate()


def fill_in(text, params):
    """The equation text with each parameter name replaced by its value (negative values in brackets)."""
    for name in sorted(params, key=len, reverse=True):  # 'a1' before 'a'
        value = f"{params[name]:g}" if params[name] >= 0 else f"({params[name]:g})"
        text = re.sub(rf'\b{name}\b', value, text)
    return text


def print_equations(model, diffusion):
    spec = MODELS[model['name']]
    params = model['params']
    f, g = spec.equations
    width = max(len(f), len(g), len(fill_in(f, params)), len(fill_in(g, params)))
    print(f"\n{model['name']}: " + ', '.join(f"{k} = {v:g}" for k, v in params.items()))
    print(f"  du/dt = {f:<{width}}  + Du L u")
    print(f"  dv/dt = {g:<{width}}  + Dv L v")
    print(f"  du/dt = {fill_in(f, params):<{width}}  + {diffusion['Du']:.4g} L u")
    print(f"  dv/dt = {fill_in(g, params):<{width}}  + {diffusion['Dv']:.4g} L v")
    print("  (L = graph Laplacian of the robot network)\n")


def setup(cfg):
    """Cells 1-3: steady state, Du/Dv, network, linear stability, dt and T. Works on a copy, so cfg itself is
    unchanged and can be reused (e.g. replace(cfg, grid_size=20)). Prints the reaction-diffusion equations."""
    cfg = replace(cfg)
    if cfg.model not in MODELS:
        raise ValueError(f"unknown model '{cfg.model}' - choose from {', '.join(MODELS)}")
    unknown = set(cfg.model_params) - set(MODELS[cfg.model].params)
    if unknown:
        raise ValueError(f"{cfg.model} has no parameter(s) {', '.join(sorted(unknown))} - its parameters are "
                         + ', '.join(f"{k} (default {v:g})" for k, v in MODELS[cfg.model].params.items()))
    model = build_model(cfg)
    diffusion = design_diffusion(cfg, model)
    print_equations(model, diffusion)
    net = build_network(cfg, model)
    if net['n_components'] > 1:
        print(f"WARNING: the network has split into {net['n_components']} disconnected pieces "
              f"({net['isolated']} isolated nodes) - each evolves on its own. Lower missing_nodes / edge_dropout.")
    if cfg.start_seed is not None:
        seed_fraction = np.any(net['initial'] != seed_background(model)[0] + np.array([cfg.start_offset, 0.0]),
                               axis=1).mean()
        if seed_fraction > 0.5:
            print(f"WARNING: the seeded patch covers {seed_fraction:.0%} of the domain - it has no room to spread or "
                  "divide (Gray-Scott starves and dies). Shrink start_seed's radius or increase grid_size.")
        if seed_fraction == 0:
            print("WARNING: the seeded patch lies outside the domain (e.g. in the hole of a ring), so nothing is "
                  "seeded. Move it onto the domain with seed_centre=(x, y).")
    growth = growth_rates(model, diffusion, net['eigvals'])
    leading = mode_eigenvalues(model['J'], diffusion['Du'], diffusion['Dv'], net['eigvals'])[0]
    prediction = predict_behaviour(net['eigvals'], leading)
    if cfg.allow_oscillatory and model['start'] not in ('oscillatory', 'unstable'):
        print(f"Note: allow_oscillatory has no effect - the steady state is a {model['kind']}, so every oscillatory "
              "mode decays (Re λ <= tr(J)/2 < 0). Change model_params to make it an unstable spiral, "
              "e.g. Schnakenberg b = 0.5.")
    complex_modes = np.abs(leading.imag) > 1e-9
    if model['start'] == 'oscillatory' and not complex_modes[np.abs(net['eigvals']) > 1e-9].any():
        print("Note: only the uniform mode (Λ = 0) falls in the oscillatory region - the network's nearest mode "
              f"(Λ = {net['eigvals'][np.abs(net['eigvals']) > 1e-9].max():.3g}) is past it. Add robots (grid_size) "
              "or bring Dv/Du closer to 1 (Du = Dv makes every mode oscillatory).")
    if cfg.start_seed is None and model['start'] != 'saddle' and growth.max() <= 1e-9:
        print("Note: no mode grows from the steady state, so starting from noise the network just returns to uniform. "
              "Start from a patch instead, e.g. start_seed=(3, None)"
              + (" with seed_centre on the ring" if 'ring' in getattr(cfg.shape, '__name__', '') else '')
              + (", and give T (T=None gives 20000 here)" if cfg.T is None else '') + ".")
    check_timestep(cfg, model, diffusion, net)
    if cfg.T is None:
        cfg.T = 20 / max(growth.max(), 1e-3)
    n_steps = int(round(cfg.T / cfg.dt))
    return Study(cfg, model, diffusion, net, growth, leading, prediction, n_steps)
