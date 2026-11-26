"""Turing patterns on 3D robot networks: a ring stacked into a cylinder, a torus, a sphere, a solid block.

    from turing import Config, setup_3d, cylinder, show_surface
    s = setup_3d(Config(model='schnakenberg', dt='auto', T=None), cylinder(n_ring=8, n_layers=6))
    s.simulate()
    show_surface(s)

The reaction-diffusion equations only need the network's graph Laplacian, so the model, Du/Dv design and linear
stability are the same as in 2D (turing.core). Only the network and the figures are new.
Config fields that describe the 2D lattice (grid_size, threshold, shape, start_seed, irregularities) are ignored.
"""
import contextlib
import io
from dataclasses import dataclass, replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from .bifurcation import bifurcation_parameter, turing_crossings, turing_sweep
from .config import MODELS
from .core import (build_model, check_timestep, design_diffusion, graph_fourier_power, growth_rates,
                   mode_eigenvalues, predict_behaviour)
from .study import print_equations

LOG_POINTS = 500        # u is logged this many times over a run
SETTLE_TOLERANCE = 1e-3  # settled when max |du/dt| < this × the pattern's size
SAME_LAMBDA = 1e-6       # Laplacian eigenvalues closer than this count as one (degenerate) mode
FLAT = 1e-3              # u varies by less than this across the robots -> no pattern (uniform)


# === SHAPES: each returns {'name', 'pos' (N, 3), 'A' (N, N), 'unroll': what the flat view needs}

def _connected(A, name):
    n = connected_components(A, directed=False)[0]
    if n > 1:
        raise ValueError(f"the {name} network has split into {n} pieces - increase its link distance.")
    return A


def _ring_stack(n_ring, n_layers, closed):
    """Robot (i, j) = i-th round the ring, j-th layer; linked to i±1 (wrapping) and j±1 (wrapping if closed)."""
    i, j = np.meshgrid(np.arange(n_ring), np.arange(n_layers))
    i, j = i.ravel(), j.ravel()
    di = np.abs(i[:, None] - i[None, :])
    dj = np.abs(j[:, None] - j[None, :])
    di = np.minimum(di, n_ring - di)
    if closed:
        dj = np.minimum(dj, n_layers - dj)
    A = ((di + dj) == 1).astype(float)
    if n_ring == 2:  # i±1 is the same robot: one link, not two
        A = np.minimum(A, 1)
    return i, j, A


def cylinder(n_ring=8, n_layers=6, radius=None, spacing=1.0):
    """A ring of n_ring robots stacked n_layers high. radius None -> neighbours round the ring are 1 apart."""
    radius = radius or 1 / (2 * np.sin(np.pi / n_ring))
    i, j, A = _ring_stack(n_ring, n_layers, closed=False)
    theta = 2 * np.pi * i / n_ring
    pos = np.column_stack([radius * np.cos(theta), radius * np.sin(theta), j * spacing])
    return {'name': 'cylinder', 'pos': pos, 'A': _connected(A, 'cylinder'),
            'unroll': {'kind': 'grid', 'i': i, 'j': j, 'n_ring': n_ring, 'n_layers': n_layers, 'closed': False,
                       'labels': ('angle round the ring (°)', 'layer')}}


def torus(n_ring=8, n_tube=12):
    """A cylinder whose top and bottom layers join: n_tube rings of n_ring robots round a doughnut.
    Every robot has 4 neighbours, so each mode is a product of a wave round the ring and one round the tube."""
    i, j, A = _ring_stack(n_ring, n_tube, closed=True)
    r = 1 / (2 * np.sin(np.pi / n_ring))  # tube cross-section: neighbours 1 apart
    R = max(1 / (2 * np.sin(np.pi / n_tube)) + r, 2.5 * r)  # distance from the doughnut's centre to the tube's
    theta, phi = 2 * np.pi * i / n_ring, 2 * np.pi * j / n_tube
    pos = np.column_stack([(R + r * np.cos(theta)) * np.cos(phi), (R + r * np.cos(theta)) * np.sin(phi),
                           r * np.sin(theta)])
    return {'name': 'torus', 'pos': pos, 'A': _connected(A, 'torus'),
            'unroll': {'kind': 'grid', 'i': i, 'j': j, 'n_ring': n_ring, 'n_layers': n_tube, 'closed': True,
                       'labels': ('angle round the tube (°)', 'ring round the doughnut')}}


def sphere(n=100, reach=1.5):
    """n robots spread evenly over a sphere (Fibonacci points), each linked to every robot within reach × the
    typical nearest-neighbour distance (1.5 -> about 6 neighbours, like a honeycomb)."""
    k = np.arange(n) + 0.5
    lat = np.arcsin(1 - 2 * k / n)
    lon = (np.pi * (1 + 5 ** 0.5) * k) % (2 * np.pi) - np.pi
    unit = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    dist = cdist(unit, unit)
    nearest = np.median(np.sort(dist, axis=1)[:, 1])
    A = ((dist > 0) & (dist < reach * nearest)).astype(float)
    pos = unit / nearest  # neighbours about 1 apart, as on the other shapes
    return {'name': 'sphere', 'pos': pos, 'A': _connected(A, 'sphere'),
            'unroll': {'kind': 'map', 'lon': lon, 'lat': lat}}


def lattice(nx=6, ny=6, nz=6):
    """A solid nx × ny × nz block of robots, each linked to its 6 face neighbours."""
    x, y, z = (a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij'))
    pos = np.column_stack([x, y, z]).astype(float)
    A = (np.abs(pos[:, None] - pos[None, :]).sum(-1) == 1).astype(float)
    return {'name': 'lattice', 'pos': pos, 'A': _connected(A, 'lattice'),
            'unroll': {'kind': 'slices', 'x': x, 'y': y, 'z': z, 'shape': (nx, ny, nz)}}


# === SETUP & SIMULATE

@dataclass
class Study3D:
    cfg: object
    model: dict
    diffusion: dict
    surface: dict
    net: dict            # A, L, eigvals, eigvecs, degree
    growth: np.ndarray
    leading: np.ndarray
    prediction: str
    n_steps: int
    sim: dict = None

    def simulate(self):
        """Forward Euler from the steady state + noise. Returns the study, so setup_3d(...).simulate() works."""
        self.sim = run_3d(self.cfg, self.model, self.diffusion, self.net, self.n_steps)
        return self

    def simulated(self):
        return self if self.sim is not None else self.simulate()


def setup_3d(cfg, surface):
    """setup() for a 3D network: steady state, Du/Dv, Laplacian, linear stability, dt and T. Works on a copy of cfg."""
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

    A = surface['A']
    L = A - np.diag(A.sum(axis=0))
    eigvals, eigvecs = np.linalg.eigh(L)
    net = {'A': A, 'L': L, 'eigvals': eigvals, 'eigvecs': eigvecs, 'degree': A.sum(axis=0)}

    growth = growth_rates(model, diffusion, eigvals)
    leading = mode_eigenvalues(model['J'], diffusion['Du'], diffusion['Dv'], eigvals)[0]
    prediction = predict_behaviour(eigvals, leading)
    if model['start'] != 'saddle' and growth.max() <= 1e-9:
        print(f"Note: no mode of this {surface['name']} grows, so the noise dies away. Make it bigger (more robots), "
              "or move target_mode / Du, Dv so an unstable band of Λ falls on its eigenvalues (see show_modes_3d).")
    check_timestep(cfg, model, diffusion, net)
    if cfg.T is None:
        cfg.T = 20 / max(growth.max(), 1e-3)
    n_steps = int(round(cfg.T / cfg.dt))
    return Study3D(cfg, model, diffusion, surface, net, growth, leading, prediction, n_steps)


def rates(model, diffusion, L, u, v):
    return (model['f'](u, v) + diffusion['Du'] * (L @ u), model['g'](u, v) + diffusion['Dv'] * (L @ v))


def run_3d(cfg, model, diffusion, net, n_steps):
    L, n = net['L'], len(net['eigvals'])
    rng = np.random.default_rng(cfg.seed)
    u0, v0 = model['steady_state'] + np.array([cfg.start_offset, 0.0])
    u = u0 + cfg.initial_noise * rng.standard_normal(n)
    v = v0 + cfg.initial_noise * rng.standard_normal(n)
    every = max(1, n_steps // LOG_POINTS)
    t_log, u_log, v_log = [0.0], [u.copy()], [v.copy()]
    for step in range(1, n_steps + 1):
        du, dv = rates(model, diffusion, L, u, v)
        u, v = u + cfg.dt * du, v + cfg.dt * dv
        if step % every == 0 or step == n_steps:
            if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v))):
                raise RuntimeError("Simulation blew up - reduce dt (see any timestep warning above).")
            t_log.append(step * cfg.dt)
            u_log.append(u.copy())
            v_log.append(v.copy())

    du, _ = rates(model, diffusion, L, u, v)
    amplitude = np.abs(u - model['steady_state'][0]).max()
    spread = u.max() - u.min()
    settled = np.abs(du).max() < SETTLE_TOLERANCE * max(spread, 1e-12)
    return {'u': u, 'v': v, 't': np.array(t_log), 'u_log': np.array(u_log), 'v_log': np.array(v_log),
            'amplitude': amplitude, 'spread': spread, 'settled': bool(settled),
            'mode_power': mode_groups(net['eigvals'], graph_fourier_power(u, net['eigvecs']))}


# === MODES

def mode_groups(eigvals, values=None):
    """Group (near-)equal Laplacian eigenvalues: [(Λ, indices, summed values)], uniform mode (Λ = 0) left out."""
    groups, start = [], 0
    for k in range(1, len(eigvals) + 1):
        if k == len(eigvals) or eigvals[k] - eigvals[start] > SAME_LAMBDA:
            if abs(eigvals[start]) > SAME_LAMBDA:
                idx = np.arange(start, k)
                groups.append((eigvals[start], idx, None if values is None else values[idx].sum()))
            start = k
    return groups


def mode_name(surface, Lambda):
    """'(k round, l along)' wave numbers of a cylinder / torus mode with eigenvalue Λ ('' for other shapes)."""
    un = surface['unroll']
    if un['kind'] != 'grid':
        return ''
    n, m = un['n_ring'], un['n_layers']
    ring = lambda k: 2 - 2 * np.cos(2 * np.pi * k / n)
    along = (lambda l: 2 - 2 * np.cos(2 * np.pi * l / m)) if un['closed'] else (lambda l: 2 - 2 * np.cos(np.pi * l / m))
    matches = [f"k={k}, l={l}" for k in range(n // 2 + 1) for l in range(m // 2 + 1 if un['closed'] else m)
               if abs(-ring(k) - along(l) - Lambda) < 1e-6]
    return ' or '.join(matches)


def dominant_mode(s):
    Lambda, idx, power = max(s.sim['mode_power'], key=lambda g: g[2])
    return Lambda, idx, power


# === FIGURES

def _norm(s, values):
    u0 = s.model['steady_state'][0]
    half = max(np.abs(values - u0).max(), FLAT)  # a uniform state stays white instead of showing 1e-9 noise
    return Normalize(u0 - half, u0 + half)


def _draw_3d(ax, s, values, norm):
    pos, A = s.surface['pos'], s.net['A']
    a, b = np.nonzero(np.triu(A))
    ax.add_collection3d(Line3DCollection(np.stack([pos[a], pos[b]], axis=1), colors='0.6', linewidths=0.6))
    size = 10 + 600 / max(len(pos), 10) ** 0.75
    ax.scatter(*pos.T, c=values, cmap='bwr', norm=norm, s=size, edgecolors='k', linewidths=0.4, depthshade=False)
    extent = np.ptp(pos, axis=0) + 1e-9
    ax.set_box_aspect(extent, zoom=1.3 if extent[2] <= 1.2 * extent[:2].max() else 1.0)  # tall shapes would clip
    ax.set_axis_off()
    return ax


def _draw_unrolled(fig, spec, s, values, norm, title=None):
    """The pattern laid flat in the subplot spec: cylinder/torus -> angle × layer image, sphere -> world map,
    lattice -> one image per z-slice. Returns the axes it made."""
    un = s.surface['unroll']
    if un['kind'] == 'grid':
        ax = fig.add_subplot(spec)
        img = np.full((un['n_layers'], un['n_ring']), np.nan)
        img[un['j'], un['i']] = values
        img = np.column_stack([img, img[:, :1]])  # repeat the first column: the ring wraps round
        step = 360 / un['n_ring']
        ax.imshow(img, cmap='bwr', norm=norm, origin='lower', aspect='auto', interpolation='nearest',
                  extent=(-step / 2, 360 + step / 2, -0.5, un['n_layers'] - 0.5))
        ax.axvline(360 - step / 2, color='k', lw=0.8, ls=':')  # right of this line = the first column again
        ax.set_xticks(np.arange(0, 361, 90))
        ax.set_xlabel(un['labels'][0])
        ax.set_ylabel(un['labels'][1])
        axes = [ax]
    elif un['kind'] == 'map':
        ax = fig.add_subplot(spec, projection='mollweide')
        ax.scatter(un['lon'], un['lat'], c=values, cmap='bwr', norm=norm, s=40, edgecolors='k', linewidths=0.3)
        ax.grid(True, color='0.85', lw=0.5)
        ax.set_xticklabels([])
        ax.set_yticklabels([])  # grid lines every 15° of longitude / latitude
        axes = [ax]
    else:
        nx, ny, nz = un['shape']
        cols = int(np.ceil(np.sqrt(nz)))
        rows = -(-nz // cols)
        inner = spec.subgridspec(rows, cols, wspace=0.1, hspace=0.35)
        axes = []
        for z in range(nz):
            ax = fig.add_subplot(inner[z // cols, z % cols])
            img = np.full((ny, nx), np.nan)
            on = un['z'] == z
            img[un['y'][on], un['x'][on]] = values[on]
            ax.imshow(img, cmap='bwr', norm=norm, origin='lower', interpolation='nearest')
            ax.set_title(f"z = {z}", fontsize=9, pad=2)
            ax.set_xticks([])
            ax.set_yticks([])
            axes.append(ax)
    if title:
        axes[0].set_title(title, fontsize=10)
    return axes


def show_summary_3d(s):
    """Print the network, which modes grow, and (after a run) what the pattern became."""
    deg = s.net['degree']
    print(f"{s.surface['name']}: {len(deg)} robots, {int(deg.sum() / 2)} links, "
          f"degree {deg.min():.0f}-{deg.max():.0f} (mean {deg.mean():.2f})")
    unstable = [(L, idx) for L, idx, _ in mode_groups(s.net['eigvals']) if s.growth[idx[0]] > 1e-9]
    if unstable:
        Ls = [L for L, _ in unstable]
        print(f"{len(unstable)} unstable mode(s) (Λ from {min(Ls):.3g} to {max(Ls):.3g}); "
              f"fastest grows at {s.growth.max():.3g}")
    else:
        print("no unstable modes")
    print(f"Prediction: {s.prediction}")
    if s.sim is not None:
        Lambda, idx, power = dominant_mode(s)
        name = mode_name(s.surface, Lambda)
        print(f"After t = {s.sim['t'][-1]:.4g}: u spans {s.sim['spread']:.3g} "
              f"({'settled - stationary' if s.sim['settled'] else 'NOT settled - still changing'}); "
              f"dominant mode Λ = {Lambda:.3g}{f' ({name})' if name else ''} holds {power:.0%} of the pattern")


def show_surface(s, field='u'):
    """The final pattern: on the 3D shape (drag to rotate in the interactive window) and laid flat."""
    s = s.simulated()
    values = s.sim[field]
    norm = _norm(s, values) if field == 'u' else Normalize(values.min(), values.max())
    flat_wide = s.surface['unroll']['kind'] != 'grid'
    fig = plt.figure(figsize=(13, 5.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.25 if flat_wide else 1, 0.04], wspace=0.2)
    _draw_3d(fig.add_subplot(gs[0], projection='3d'), s, values, norm)
    _draw_unrolled(fig, gs[1], s, values, norm)
    fig.colorbar(plt.cm.ScalarMappable(norm, 'bwr'), cax=fig.add_subplot(gs[2]), label=field)
    Lambda, _, power = dominant_mode(s)
    name = mode_name(s.surface, Lambda)
    fig.suptitle(f"{s.model['name']} on a {s.surface['name']} of {len(values)} robots  "
                 f"(Du = {s.diffusion['Du']:.3g}, Dv = {s.diffusion['Dv']:.3g})\n"
                 f"{'stationary' if s.sim['settled'] else 'still changing'} - dominant mode Λ = {Lambda:.3g}"
                 f"{f' ({name})' if name else ''}, {power:.0%} of the pattern", fontsize=11)
    plt.show()
    return fig


def show_modes_3d(s, n=4):
    """The n fastest-growing network modes laid flat: the patterns linear theory says can appear.
    A degenerate mode (several eigenvectors, same Λ) is shown by one of its eigenvectors - any rotation of it
    round the shape is equally likely."""
    groups = sorted(mode_groups(s.net['eigvals']), key=lambda g: -s.growth[g[1][0]])[:n]
    flat_wide = s.surface['unroll']['kind'] != 'grid'
    fig = plt.figure(figsize=(3.6 * len(groups) * (1.3 if flat_wide else 1), 3.6))
    gs = fig.add_gridspec(1, len(groups), wspace=0.35)
    for k, (Lambda, idx, _) in enumerate(groups):
        vec = s.net['eigvecs'][:, idx[0]]
        half = np.abs(vec).max()
        name = mode_name(s.surface, Lambda)
        _draw_unrolled(fig, gs[k], s, vec, Normalize(-half, half),
                       title=f"Λ = {Lambda:.3g}, growth {s.growth[idx[0]]:.2g}"
                             + (f" (×{len(idx)})" if len(idx) > 1 else '') + (f"\n{name}" if name else ''))
    fig.suptitle(f"Fastest-growing modes of the {s.surface['name']} (red/blue = above/below the steady state)",
                 fontsize=11)
    fig.subplots_adjust(top=0.78, bottom=0.18)
    plt.show()
    return fig


def show_growth_3d(s):
    """u(t) of every robot: the pattern is stationary once the lines go flat."""
    s = s.simulated()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(s.sim['t'], s.sim['u_log'], lw=0.6, alpha=0.6)
    ax.axhline(s.model['steady_state'][0], color='k', lw=0.8, ls='--', label='steady state u0')
    ax.set_xlabel('time')
    ax.set_ylabel('u')
    ax.legend(loc='upper right', frameon=False)
    ax.set_title(f"u of each of the {s.sim['u'].size} robots", fontsize=10)
    fig.tight_layout()
    plt.show()
    return fig


# === BIFURCATION -> PATTERNS: run the network across a kinetic parameter, Du and Dv held fixed

def recent_range(sim):
    """max - min u over every robot and the last fifth of the run: the pattern's size, or for robots that still
    oscillate (even all in step), the size of the oscillation."""
    return float(np.ptp(sim['u_log'][-max(len(sim['u_log']) // 5, 2):]))


def classify_run(sim):
    """'uniform', 'stationary pattern' or 'oscillating', from the last fifth of a run."""
    tail = sim['u_log'][-max(len(sim['u_log']) // 5, 2):]
    swing = np.ptp(tail, axis=0).max()  # how far the busiest robot still moves
    if swing > 10 * FLAT and not sim['settled']:
        return 'oscillating'
    return 'uniform' if sim['spread'] < FLAT else 'stationary pattern'


def pattern_sweep_3d(s, name, values, T=None):
    """Simulate s's network at each value of kinetic parameter name, everything else (Du, Dv too) as in s.
    Returns one dict per value: value, study (None if the model has no usable state there), kind."""
    runs = []
    for value in values:
        cfg = replace(s.cfg, model_params={**s.model['params'], name: float(value)},
                      Du=s.diffusion['Du'], Dv=s.diffusion['Dv'], T=T or s.cfg.T,
                      dt='auto' if s.cfg.auto_dt else s.cfg.dt)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                run = setup_3d(cfg, s.surface).simulate()
            runs.append({'value': value, 'study': run, 'kind': classify_run(run.sim)})
        except (ValueError, RuntimeError) as err:
            runs.append({'value': value, 'study': None, 'kind': f'failed: {err}'})
        print(f"  {name} = {value:<8.4g} {runs[-1]['kind']}"
              + (f" (u range {recent_range(run.sim):.3g})" if runs[-1]['study'] is not None else ''))
    return runs


KIND_STYLE = {'uniform': ('o', '0.6'), 'stationary pattern': ('s', 'tab:red'), 'oscillating': ('^', 'tab:green')}


def _robot_phase_plane(ax, run, u_range, v_range):
    """Nullclines, the uniform steady state, and where each robot sits at the end (coloured as in the pattern).
    If the robots still oscillate, their paths over the last fifth of the run are drawn too."""
    model = run.model
    uu, vv = np.meshgrid(np.linspace(*u_range, 150), np.linspace(*v_range, 150))
    ax.contour(uu, vv, model['f'](uu, vv), levels=[0], colors='tab:red', linewidths=1)
    ax.contour(uu, vv, model['g'](uu, vv), levels=[0], colors='tab:blue', linewidths=1)
    if classify_run(run.sim) == 'oscillating':
        tail = slice(-max(len(run.sim['t']) // 5, 2), None)
        ax.plot(run.sim['u_log'][tail], run.sim['v_log'][tail], color='0.5', lw=0.4, alpha=0.5)
    ax.scatter(run.sim['u'], run.sim['v'], c=run.sim['u'], cmap='bwr', norm=_norm(run, run.sim['u']), s=14,
               edgecolors='k', linewidths=0.3, zorder=4)
    ax.plot(*model['steady_state'], 'kx', ms=8, mew=1.5, zorder=5)
    ax.set_xlim(u_range)
    ax.set_ylim(v_range)


def _state_range(runs, model_spec):
    """Phase-plane limits that hold every robot of every run (and the model's own phase_range)."""
    u = np.concatenate([r['study'].sim['u_log'][-1:].ravel() for r in runs] + [np.array(model_spec.phase_range[0])])
    v = np.concatenate([r['study'].sim['v_log'][-1:].ravel() for r in runs] + [np.array(model_spec.phase_range[1])])
    pad = lambda x: (x.min() - 0.05 * np.ptp(x), x.max() + 0.05 * np.ptp(x))
    return pad(u), pad(v)


def show_pattern_bifurcation_3d(s, name=None, values=None, n=7, T=None):
    """How the pattern on s's network changes across a bifurcation of one kinetic parameter (Du, Dv held fixed).

    Rows of the figure:
      1. size: max - min u over the robots (and over the end of the run, so an oscillation in step counts too)
         against the parameter - the simulated branch.
         Square = stationary pattern, triangle = still oscillating, circle = uniform (no pattern).
      2. linear theory: growth rate of the fastest uniform and non-uniform mode. Dotted lines = where one crosses 0
         (Turing / Hopf points), the same crossings show_turing_bifurcation prints.
      3. the final pattern at each value, laid flat.
      4. the phase plane at each value: nullclines (red du/dt = 0, blue dv/dt = 0), x = uniform steady state, dots =
         where each robot ends up. A Turing pattern splits the robots along the nullclines; an oscillation drags
         them round a loop (grey paths).
    name/values None -> the model's bifurcation parameter and range (MODELS[...].bifurcation), n values across it.
    T None -> s.cfg.T. Returns (runs, figure)."""
    spec = MODELS[s.cfg.model]
    if name is None:
        name, (lo, hi) = bifurcation_parameter(spec, s.cfg.model)
        values = np.linspace(lo, hi, n) if values is None else np.asarray(values, float)
    elif values is None:
        raise ValueError(f"give the values of {name} to run, e.g. values=np.linspace(0.3, 1.5, 7)")
    values = np.asarray(values, float)
    print(f"Running the {s.surface['name']} at {len(values)} values of {name} "
          f"(Du = {s.diffusion['Du']:.3g}, Dv = {s.diffusion['Dv']:.3g} fixed):")
    runs = pattern_sweep_3d(s, name, values, T)
    ok = [r for r in runs if r['study'] is not None]
    if not ok:
        raise RuntimeError(f"no run worked across {name} = {values.min():g} to {values.max():g}")

    fine = np.linspace(values.min(), values.max(), 200)
    sweep = turing_sweep(s.cfg, s.model, s.diffusion, s.net, name, fine)
    crossings = turing_crossings(sweep)
    for at, kind, change in crossings:
        print(f"Linear theory: at {name} = {at:.4g} the network {change} an unstable mode - {kind}")

    cols = len(runs)
    flat_wide = s.surface['unroll']['kind'] != 'grid'
    fig = plt.figure(figsize=(max(2.4 * cols * (1.3 if flat_wide else 1), 10), 12))
    gs = fig.add_gridspec(4, cols, height_ratios=[1.1, 0.8, 1.2, 1.2], hspace=0.55, wspace=0.35,
                          top=0.95, bottom=0.05)

    ax = fig.add_subplot(gs[0, :])
    for kind, (marker, colour) in KIND_STYLE.items():
        pts = [(r['value'], recent_range(r['study'].sim)) for r in ok if r['kind'] == kind]
        if pts:
            ax.plot(*zip(*pts), marker, color=colour, ms=8, ls='none', label=kind)
    ax.plot([r['value'] for r in ok], [recent_range(r['study'].sim) for r in ok], color='0.7', lw=1, zorder=0)
    ax.set_ylabel('size\n(max − min u)')
    ax.legend(frameon=False, fontsize=9, loc='upper left', bbox_to_anchor=(1.0, 1))
    ax.set_title(f"{s.model['name']} on a {s.surface['name']} of {len(s.net['eigvals'])} robots: pattern across "
                 f"{name}  (Du = {s.diffusion['Du']:.3g}, Dv = {s.diffusion['Dv']:.3g})", fontsize=11)
    top = ax

    ax = fig.add_subplot(gs[1, :], sharex=top)
    uniform = np.abs(sweep['modes']) < 1e-9
    if uniform.any():
        ax.plot(sweep['values'], sweep['network'][:, uniform].real.max(axis=1), color='tab:green',
                label='uniform mode (Hopf)')
    if (~uniform).any():
        ax.plot(sweep['values'], sweep['network'][:, ~uniform].real.max(axis=1), color='tab:red',
                label='fastest non-uniform mode (Turing)')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_ylabel('growth rate\nRe λ')
    ax.set_xlabel(name)
    ax.legend(frameon=False, fontsize=9, loc='upper left', bbox_to_anchor=(1.0, 1))
    for a in (top, ax):
        for at, kind, _ in crossings:
            a.axvline(at, color='0.3', ls=':', lw=1)
        a.axvline(s.model['params'][name], color='tab:blue', lw=1, alpha=0.5)
    top.text(s.model['params'][name], top.get_ylim()[1], ' current', color='tab:blue', fontsize=8, va='top')
    plt.setp(top.get_xticklabels(), visible=False)

    u_range, v_range = _state_range(ok, spec)
    for c, r in enumerate(runs):
        if r['study'] is None:
            fig.add_subplot(gs[2, c]).set_axis_off()
            continue
        run = r['study']
        flat_axes = _draw_unrolled(fig, gs[2, c], run, run.sim['u'], _norm(run, run.sim['u']),
                                   title=f"{name} = {r['value']:.3g}\n{r['kind']}")
        if c > 0:
            flat_axes[0].set_ylabel('')
        pp = fig.add_subplot(gs[3, c])
        _robot_phase_plane(pp, run, u_range, v_range)
        pp.set_xlabel('u', fontsize=9)
        pp.tick_params(labelsize=8)
        if c == 0:
            pp.set_ylabel('v', fontsize=9)
    plt.show()
    return runs, fig


def show_pattern_phase_plane_3d(s):
    """The phase plane of s's own run: nullclines, the uniform steady state (x) and every robot's final (u, v),
    coloured as in show_surface. Robots in a Turing pattern sit apart along the nullclines; robots that still
    oscillate are shown with their recent paths."""
    s = s.simulated()
    spec = MODELS[s.cfg.model]
    u_range, v_range = _state_range([{'study': s}], spec)
    fig, ax = plt.subplots(figsize=(6.5, 5.5), constrained_layout=True)
    _robot_phase_plane(ax, s, u_range, v_range)
    ax.set_xlabel('u')
    ax.set_ylabel('v')
    ax.set_title(f"{s.model['name']} on a {s.surface['name']}: where each robot ends up ({classify_run(s.sim)})\n"
                 "red = u-nullcline, blue = v-nullcline, x = uniform steady state", fontsize=10)
    plt.show()
    return fig
