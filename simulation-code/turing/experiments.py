"""Old cells 11-14, 15b and 16: repeats, sweeps, seeded start, cutting the ring and the behaviour map. Most of
these run many simulations, so they are slow."""
import copy
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from scipy import ndimage
from scipy.sparse.csgraph import connected_components

import shapes
from .config import MODELS
from .core import (analyse, build_model, chain_links, chain_type, check_timestep, design_diffusion,
    growth_rates, initial_state, motion_grid, MOTION_CLASSES, run, seed_background, to_grid, wavelength)


def repeat_seeds(cfg, model, diffusion, net, growth, n_steps):
    runs = []
    for seed in range(cfg.n_repeats):
        cfg_seed = replace(cfg, seed=seed)
        net_seed = {**net, 'initial': initial_state(cfg_seed, model)}  # same network, new noise
        res_seed = analyse(cfg_seed, model, net_seed, run(cfg_seed, model, diffusion, net_seed, n_steps), growth)
        runs.append({'seed': seed, 'u_grid': res_seed['u_grid'], 'observed': res_seed['observed'],
                     'mode': res_seed['measured_mode'], 'growth': res_seed['measured_growth'],
                     'dct_wavelength': res_seed.get('dct_wavelength', np.nan)})
        print(f"  seed {seed}: Λ = {res_seed['measured_mode']:.3f}, λ = {res_seed['measured_growth']:.3f}, "
              f"{res_seed['observed']}")
    return runs


def summarise_repeats(cfg, runs, res):
    modes = np.array([r['mode'] for r in runs])
    rates = np.array([r['growth'] for r in runs])
    lengths = np.array([wavelength(m) for m in modes])
    outcomes, counts = np.unique([r['observed'] for r in runs], return_counts=True)

    print('\n' + '=' * 60)
    print(f"  {cfg.n_repeats} seeds")
    print(f"  Dominant mode Λ      {modes.mean():.3f} ± {modes.std():.3f}   (predicted {res['predicted_mode']:.3f})")
    print(f"  Wavelength 2π/√-Λ    {lengths.mean():.2f} ± {lengths.std():.2f}")
    print(f"  Growth rate λ        {np.nanmean(rates):.3f} ± {np.nanstd(rates):.3f}   "
          f"(predicted {res['predicted_growth']:.3f})")
    for outcome, count in zip(outcomes, counts):
        print(f"  {count:>3} × {outcome}")
    print('=' * 60 + '\n')


def plot_repeats(cfg, model, diffusion, runs, res):
    n = len(runs)
    fig = plt.figure(figsize=(max(2 * n, 8), 6), constrained_layout=True)
    gs = GridSpec(2, n, figure=fig, height_ratios=[1, 1.4])
    u0 = model['steady_state'][0]

    for k, r in enumerate(runs):
        ax = fig.add_subplot(gs[0, k])
        lim = np.nanmax(np.abs(r['u_grid'] - u0)) or 1
        ax.imshow(r['u_grid'], cmap='bwr', vmin=u0 - lim, vmax=u0 + lim, origin='lower', interpolation='nearest')
        ax.set_title(f"seed {r['seed']}\nΛ = {r['mode']:.2f}", fontsize=9)
        ax.set_axis_off()

    ax = fig.add_subplot(gs[1, :])
    modes, counts = np.unique(np.round([r['mode'] for r in runs], 4), return_counts=True)
    ax.vlines(modes, 0, counts, color='tab:purple', lw=4, zorder=3)
    ax.axvline(res['predicted_mode'], color='tab:red', ls='--', label=f"predicted Λ = {res['predicted_mode']:.2f}")
    if diffusion['designed'] and cfg.target_mode is not None:
        ax.axvline(cfg.target_mode, color='tab:green', ls='--', label=f'target Λ_m = {cfg.target_mode}')
    ax.set_xlabel('Dominant Laplacian eigenvalue Λ of the final pattern')
    ax.set_ylabel('Number of seeds')
    ax.set_yticks(range(0, counts.max() + 1))
    ax.set_title('Which mode wins, across random initial conditions')
    ax.legend(fontsize=9)
    plt.show()
    return fig


# === 12. SWEEP: target mode vs the mode that actually wins
# For each target Λ_m in cfg.sweep_modes: redesign Du, Dv (same target_growth), note which discrete
# network mode linear theory picks, then run cfg.sweep_repeats seeds and measure the dominant GFT mode.
# Points on the dashed y = x line mean the design hits its target.
# Cost ~ len(sweep_modes) × sweep_repeats simulations - reduce grid_size or sweep_repeats to speed up.

def sweep_target_modes(cfg, model, net):
    rows = []
    for target in cfg.sweep_modes:
        cfg_t = replace(cfg, target_mode=target, Du=None, Dv=None)
        diffusion_t = design_diffusion(cfg_t, model)
        growth_t = growth_rates(model, diffusion_t, net['eigvals'])
        check_timestep(cfg_t, model, diffusion_t, net, f" (target Λ = {target:g})")
        cfg_t.T = 20 / max(growth_t.max(), 1e-3)
        n_steps_t = int(round(cfg_t.T / cfg_t.dt))

        predicted = net['eigvals'][np.argmax(growth_t)]
        measured, observed, shapes_seen = [], [], []
        for seed in range(cfg.sweep_repeats):
            cfg_s = replace(cfg_t, seed=seed)
            net_s = {**net, 'initial': initial_state(cfg_s, model)}
            res_s = analyse(cfg_s, model, net_s, run(cfg_s, model, diffusion_t, net_s, n_steps_t), growth_t)
            if seed == 0:  # keep one final pattern per target for plot_sweep_examples
                example = {'u_grid': res_s['u_grid'], 'mode': res_s['measured_mode'], 'type': res_s['shape']['type']}
            measured.append(res_s['measured_mode'])
            observed.append(res_s['observed'])
            shapes_seen.append(res_s['shape']['type'])

        measured = np.array(measured)
        types, counts = np.unique(shapes_seen, return_counts=True)
        rows.append({'target': target, 'predicted': predicted, 'measured': measured,
                     'Du': diffusion_t['Du'], 'Dv': diffusion_t['Dv'],
                     'pattern': types[np.argmax(counts)], 'example': example,
                     'hit_rate': np.isclose(measured, predicted).mean(),
                     'settled': np.mean([o == 'stationary pattern' for o in observed])})
        print(f"  target {target:>6.2f}: predicted {predicted:.3f}, measured {measured.mean():.3f} ± {measured.std():.3f}")
    return rows


def summarise_sweep(rows):
    print('\n' + '=' * 108)
    print(f"  {'target Λ_m':>10}{'Du':>9}{'Dv':>9}{'predicted Λ':>13}{'measured Λ':>18}"
          f"{'hits':>8}{'settled':>9}   pattern (most common)")
    for r in rows:
        m = r['measured']
        print(f"  {r['target']:>10.2f}{r['Du']:>9.3g}{r['Dv']:>9.3g}{r['predicted']:>13.3f}"
              f"{f'{m.mean():.3f} ± {m.std():.3f}':>18}{r['hit_rate']:>8.0%}{r['settled']:>9.0%}   {r['pattern']}")
    print("  hits = seeds whose dominant mode is exactly the predicted one; settled = stationary at the end")
    print('=' * 108 + '\n')


def plot_sweep(cfg, rows):
    targets = np.array([r['target'] for r in rows])
    predicted = np.array([r['predicted'] for r in rows])
    measured = [r['measured'] for r in rows]
    to_length = np.vectorize(wavelength)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    panels = [
        (axes[0], targets, predicted, measured, 'Laplacian eigenvalue Λ'),
        (axes[1], to_length(targets), to_length(predicted), [to_length(m) for m in measured],
         'wavelength ℓ = 2π/√-Λ (grid units)'),
    ]
    for ax, x, pred, meas, quantity in panels:
        lo, hi = min(x.min(), np.min(np.concatenate(meas))), max(x.max(), np.max(np.concatenate(meas)))
        ax.plot([lo, hi], [lo, hi], color='0.6', ls='--', lw=1, label='target (y = x)')
        for xi, mi in zip(x, meas):
            ax.scatter(np.full(len(mi), xi), mi, s=14, color='tab:purple', alpha=0.35, linewidths=0)
        ax.errorbar(x, [m.mean() for m in meas], yerr=[m.std() for m in meas], fmt='o', color='tab:purple',
                    ms=7, capsize=4, label=f'measured (mean ± std, {cfg.sweep_repeats} seeds)')
        ax.plot(x, pred, 'D', color='tab:red', ms=6, mfc='none', mew=1.5, label='predicted network mode')
        ax.set_xlabel(f'target {quantity}')
        ax.set_ylabel(f'dominant {quantity}')
        ax.legend(fontsize=9)

    axes[0].set_title('Dominant mode vs target')
    axes[1].set_title('Pattern wavelength vs target')
    fig.suptitle(f"{cfg.model}, target growth λ_m = {cfg.target_growth}, "
                 f"{cfg.grid_size}×{cfg.grid_size} grid, threshold {cfg.threshold}", fontsize=12)
    plt.show()
    return fig


def plot_sweep_examples(cfg, model, rows):
    """Final pattern (seed 0) for each target, with a bar the length of the target wavelength."""
    u0 = model['steady_state'][0]
    fig, axes = plt.subplots(1, len(rows), figsize=(max(2.3 * len(rows), 8), 3.9),
                             constrained_layout=True, squeeze=False)
    for ax, r in zip(axes[0], rows):
        ex = r['example']
        lim = np.nanmax(np.abs(ex['u_grid'] - u0)) or 1
        ax.imshow(ex['u_grid'], cmap='bwr', vmin=u0 - lim, vmax=u0 + lim, origin='lower', interpolation='nearest')
        target_length = wavelength(r['target'])
        if target_length < 0.9 * cfg.grid_size:
            y = -0.06 * cfg.grid_size
            ax.plot([0, target_length], [y, y], color='k', lw=3, clip_on=False)
        ax.set_title(f"target Λ_m = {r['target']:g}  (ℓ = {target_length:.1f})\n"
                     f"measured Λ = {ex['mode']:.2f}  (ℓ = {wavelength(ex['mode']):.1f})\n{ex['type']}", fontsize=9)
        ax.set_axis_off()
    fig.suptitle(f"{cfg.model}: one example per target (seed 0)  -  black bar = target wavelength", fontsize=11)
    plt.show()
    return fig


# === 13. PATTERN TYPE: sweep a kinetic parameter and watch spots turn into stripes
# Uses MODELS[cfg.model].pattern_sweep = (param, values), e.g. BVAM's C: C = 0 is symmetric
# (stripes), larger C adds a quadratic asymmetry (spots). For each value Du, Dv are redesigned
# for the same target mode and growth, so only the *shape* of the pattern should change.
# Run with cfg = Config(model='bvam', ...) to use it, or 'fitzhugh_nagumo', which sweeps a Config field
# (start_offset) instead: spots of one state -> labyrinth -> spots of the other, from the same kinetics.

def sweep_pattern_type(cfg, net, n_steps):
    name, values = MODELS[cfg.model].pattern_sweep
    rows = []
    for value in values:
        if hasattr(cfg, name):  # a Config field, e.g. start_offset
            cfg_p = replace(cfg, **{name: value}, Du=None, Dv=None)
        else:                   # a kinetic parameter
            cfg_p = replace(cfg, model_params={**cfg.model_params, name: value}, Du=None, Dv=None)
        try:
            model_p = build_model(cfg_p)
            diffusion_p = design_diffusion(cfg_p, model_p)
        except ValueError as err:
            print(f"  {name} = {value:g}: skipped - {err}")
            continue
        growth_p = growth_rates(model_p, diffusion_p, net['eigvals'])
        check_timestep(cfg_p, model_p, diffusion_p, net, f" ({name} = {value:g})")
        n_steps = int(round(cfg.T / cfg_p.dt))  # same T as the main run, in this design's steps

        seeds = []
        for seed in range(cfg.sweep_repeats):
            cfg_s = replace(cfg_p, seed=seed)
            net_s = {**net, 'initial': initial_state(cfg_s, model_p)}
            res_s = analyse(cfg_s, model_p, net_s, run(cfg_s, model_p, diffusion_p, net_s, n_steps), growth_p)
            seeds.append(res_s)

        types, counts = np.unique([s['shape']['type'] for s in seeds], return_counts=True)
        rows.append({'value': value, 'u0': model_p['steady_state'][0],
                     'roundness': np.array([s['shape']['roundness'] for s in seeds]),
                     'type': types[np.argmax(counts)], 'u_grid': seeds[0]['u_grid'],
                     'settled': np.mean([s['observed'] == 'stationary pattern' for s in seeds])})
        print(f"  {name} = {value:g}: {rows[-1]['type']} (roundness {np.nanmean(rows[-1]['roundness']):.2f}, "
              f"{rows[-1]['settled']:.0%} settled)")
    return name, rows


def plot_pattern_sweep(cfg, name, rows):
    n = len(rows)
    fig = plt.figure(figsize=(max(2.2 * n, 8), 6.5), constrained_layout=True)
    gs = GridSpec(2, n, figure=fig, height_ratios=[1, 1.2])

    for k, r in enumerate(rows):
        ax = fig.add_subplot(gs[0, k])
        lim = max(np.nanmax(np.abs(r['u_grid'] - r['u0'])), 1e-3 * max(abs(r['u0']), 1))  # floor: uniform stays white
        ax.imshow(r['u_grid'], cmap='bwr', vmin=r['u0'] - lim, vmax=r['u0'] + lim,
                  origin='lower', interpolation='nearest')
        ax.set_title(f"{name} = {r['value']:g}\n{r['type']}", fontsize=9)
        ax.set_axis_off()

    ax = fig.add_subplot(gs[1, :])
    values = np.array([r['value'] for r in rows])
    ax.axhspan(0, 0.4, color='#eb6834', alpha=0.12)
    ax.axhspan(0.6, 1.0, color='#2a78d6', alpha=0.12)
    ax.text(0.99, 0.2, 'stripes / labyrinth', transform=ax.get_yaxis_transform(), ha='right', va='center',
            fontsize=9, color='0.3')
    ax.text(0.99, 0.82, 'spots', transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=9, color='0.3')
    for r in rows:
        ax.scatter(np.full(len(r['roundness']), r['value']), r['roundness'], s=14,
                   color='tab:purple', alpha=0.35, linewidths=0)
    ax.errorbar(values, [np.nanmean(r['roundness']) for r in rows], yerr=[np.nanstd(r['roundness']) for r in rows],
                fmt='o-', color='tab:purple', ms=7, capsize=4, label=f'mean ± std ({cfg.sweep_repeats} seeds)')
    ax.set_ylim(0, 1)
    ax.set_xlabel(name)
    ax.set_ylabel('blob roundness (16·area / perimeter²)')
    design = (f"target Λ_m = {cfg.target_mode}, λ_m = {cfg.target_growth}" if MODELS[cfg.model].diffusion is None
              else f"Du = {MODELS[cfg.model].diffusion[0]:g}, Dv = {MODELS[cfg.model].diffusion[1]:g}")
    ax.set_title(f"{cfg.model}: pattern type vs {name}  ({design})")
    ax.legend(fontsize=9, loc='upper left')
    plt.show()
    return fig


# === 14. SEEDED START: inject a patch of 'red' and watch it develop
# No noise: the uniform state plus a disc of raised u in the centre (cfg.start_seed, default below).
#   bistable (fitzhugh_nagumo): the patch settles into a localised spot of a set size, or vanishes
#       when Dv = 0 - the front stops.
#   Turing (schnakenberg, ...): the uniform state is itself unstable, so the patch launches a front
#       that lays the pattern down as it spreads (pattern invasion).
#   gray_scott: the uniform state is stable, yet the patch splits into spots that keep dividing
#       (self-replication) - watch the spot count double.
# Kymograph = u along the horizontal line through the centre against time:
#   a widening cone is an invading front (edge slope = front speed), a band of fixed width is a stable spot.
# Set cfg.start_seed to make the main run (cells 3-7) seeded too; otherwise this cell runs its own.

DEFAULT_SEED = (3, None)  # (radius, amplitude)


def seed_development(cfg, model, net, sim, n_times=400, fraction=0.1):
    """Front radius and disturbed area over time: nodes with |u - background| > fraction · max deviation.
    Front radius = 95th percentile of their distance from the centre, so a few nodes lighting up at the
    edges (fewer neighbours there) don't count as the front."""
    background = seed_background(model)[0][0]
    centre = (cfg.grid_size + 1) / 2
    distance = np.hypot(*(net['xy'] - centre).T)

    idx = np.unique(np.linspace(0, len(sim['t']) - 1, n_times).astype(int))
    deviation = np.abs(sim['u_log'][:, idx] - background)
    disturbed = deviation > fraction * max(deviation.max(), 1e-12)
    radius = np.array([np.percentile(distance[d], 95) if d.any() else np.nan for d in disturbed.T])
    t = sim['t'][idx]

    late = t > 0.8 * t[-1]
    if not disturbed[:, -1].any():
        outcome = 'patch vanished (back to uniform)'
    elif radius[-1] > 0.7 * distance.max():
        outcome = 'invaded the whole domain'
    elif np.nanmax(radius[late]) - np.nanmin(radius[late]) < 1:
        outcome = f'localised: front stopped at radius {radius[-1]:.1f}'
    else:
        outcome = 'still spreading'

    # number of separate spots: blobs raised by more than half of that frame's peak (so spots that dim
    # while pinching apart still count); frames with almost no rise left count as 0
    rise = sim['u_log'][:, idx] - background
    peak = rise.max(axis=0)
    spots = np.array([ndimage.label(to_grid(r > 0.5 * p, net['xy'], cfg.grid_size) == 1)[1]
                      if p > 0.1 * max(peak.max(), 1e-12) else 0 for r, p in zip(rise.T, peak)])
    if disturbed[:, -1].any() and (spots > 0).any():
        outcome += f"  ({spots[spots > 0][0]} → {spots[-1]} spots)"

    # front speed from the spreading phase: 20-80% of the way to the furthest radius reached
    r0 = radius[np.isfinite(radius)][0] if np.isfinite(radius).any() else np.nan
    span = np.nanmax(radius) - r0 if np.isfinite(r0) else 0
    growing = (radius > r0 + 0.2 * span) & (radius < r0 + 0.8 * span)
    speed = np.polyfit(t[growing], radius[growing], 1)[0] if span > 3 and growing.sum() > 2 else np.nan

    row = net['xy'][:, 1] == int(centre)
    order = np.argsort(net['xy'][row, 0])
    return {'t': t, 'radius': radius, 'area': disturbed.mean(axis=0), 'spots': spots, 'speed': speed, 'outcome': outcome,
            'kymograph': sim['u_log'][row][order][:, idx], 'kymo_x': net['xy'][row, 0][order] - centre,
            'max_distance': distance.max()}


def plot_seed_development(cfg, model, net, sim, dev):
    u_mid = model['steady_state'][0]  # colour midpoint: steady state (Turing) or saddle (bistable)
    lim = np.nanmax(np.abs(sim['u_log'] - u_mid)) or 1
    style = dict(cmap='bwr', vmin=u_mid - lim, vmax=u_mid + lim, interpolation='nearest')

    fig = plt.figure(figsize=(17, 8.5), constrained_layout=True)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1, 1.5])
    top, bottom = gs[0].subgridspec(1, cfg.n_snapshots), gs[1].subgridspec(1, 4)
    for k, i in enumerate(np.linspace(0, len(sim['t']) - 1, cfg.n_snapshots).astype(int)):
        ax = fig.add_subplot(top[k])
        ax.imshow(to_grid(sim['u_log'][:, i], net['xy'], cfg.grid_size), origin='lower', **style)
        ax.set_title(f"t = {sim['t'][i]:.3g}", fontsize=10)
        ax.set_axis_off()

    ax = fig.add_subplot(bottom[0])
    t, x = dev['t'], dev['kymo_x']
    ax.imshow(dev['kymograph'], origin='lower', aspect='auto', extent=[t[0], t[-1], x[0], x[-1]], **style)
    ax.set_xlabel('time')
    ax.set_ylabel('distance from centre along x')
    ax.set_title('Kymograph: u through the centre', fontsize=10)

    ax = fig.add_subplot(bottom[1])
    ax.plot(t, dev['radius'], color='tab:purple', lw=2)
    ax.axhline(dev['max_distance'], color='0.6', ls='--', lw=1)
    ax.text(t[0], dev['max_distance'], ' domain corner', va='bottom', fontsize=9, color='0.4')
    if np.isfinite(dev['speed']):
        ax.text(0.97, 0.05, f"front speed ≈ {dev['speed']:.3g} grid units / time", transform=ax.transAxes,
                ha='right', fontsize=9, color='tab:purple')
    ax.set_ylim(0, dev['max_distance'] * 1.1)
    ax.set_xlabel('time')
    ax.set_ylabel('front radius (95% of disturbed nodes inside)')
    ax.set_title('How far the patch has spread', fontsize=10)

    ax = fig.add_subplot(bottom[2])
    ax.plot(t, dev['area'], color='tab:purple', lw=2)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel('time')
    ax.set_ylabel('fraction of nodes disturbed')
    ax.set_title('How much of the domain is patterned', fontsize=10)

    ax = fig.add_subplot(bottom[3])
    ax.step(t, dev['spots'], where='post', color='tab:purple', lw=2)
    ax.set_ylim(0, max(dev['spots'].max(), 1) * 1.1)
    ax.set_xlabel('time')
    ax.set_ylabel('number of spots')
    ax.set_title('Spot count (doubling = self-replication)', fontsize=10)

    radius, amplitude, *seed_shape = cfg.start_seed
    shape_name = seed_shape[0].__name__.replace('_outline_check', '').replace('_check', '') if seed_shape else 'disc'
    fig.suptitle(f"{model['name']}: seeded {shape_name} of radius {radius}"
                 f"{'' if amplitude is None else f', amplitude {amplitude:g}'}  →  {dev['outcome']}", fontsize=13)
    plt.show()
    return fig


# === 15b. CUT THE RING: remove robots from the developed pattern and keep running (ring -> horseshoe)
# At the end of the main run (t = T) the cfg.cut_nodes robots nearest the bottom of the ring are removed, and
# the rest carries on from its developed state for cfg.cut_T. On a one-wide ring (shapes.ring_line_check) one
# robot opens the loop: the robots either side become free ends, and links across the gap (threshold >= 2)
# are dropped. A thick ring (shapes.ring_check) needs a whole wedge across the band, so a larger cut_nodes.

def loop_angle(cfg, xy):
    """Angle of each node round the grid centre: 0 at the bottom, then right, top, left (as chain_links)."""
    xy = xy - (cfg.grid_size + 1) / 2
    return np.arctan2(xy[:, 0], -xy[:, 1]) % (2 * np.pi)


def cut_ring(cfg, net, sim):
    """Network without the cfg.cut_nodes robots nearest the bottom, its nodes starting from the end of sim."""
    angle = loop_angle(cfg, net['xy'])
    keep = np.ones(len(angle), dtype=bool)
    keep[np.argsort(np.minimum(angle, 2 * np.pi - angle))[:cfg.cut_nodes]] = False
    A, _, nodes = net['network']
    nodes = [copy.copy(node) for node, k in zip(nodes, keep) if k]  # copies: the main run's nodes keep their start
    for node, u, v in zip(nodes, sim['u'][keep], sim['v'][keep]):
        node.u, node.v = u, v
    A = A[np.ix_(keep, keep)]
    if chain_type(cfg) == 'closed':  # relink as an open chain (drops edge_dropout / missing_nodes changes)
        A = chain_links(cfg, A, nodes, chain='open')
    D = np.diag(A.sum(axis=0))
    eigvals, eigvecs = np.linalg.eigh(A - D)
    return {**net, 'initial': np.column_stack([sim['u'][keep], sim['v'][keep]]), 'xy': net['xy'][keep],
            'network': (A, D, nodes), 'eigvals': eigvals, 'eigvecs': eigvecs, 'mean_degree': np.diag(D).mean(),
            'n_components': connected_components(A, directed=False)[0], 'isolated': int((np.diag(D) == 0).sum()),
            'kept': keep}


def plot_cut(cfg, model, net, sim, cut_net, cut_sim, n_columns=800):
    """Kymograph of u round the ring before and after the cut, and the pattern just before, after and at the end."""
    u0 = model['steady_state'][0]
    keep = cut_net['kept']
    order = np.argsort(loop_angle(cfg, net['xy']))
    before = np.arange(0, len(sim['t']), max(len(sim['t']) // n_columns, 1))
    after = np.arange(0, len(cut_sim['t']), max(len(cut_sim['t']) // n_columns, 1))
    u_after = np.full((len(keep), len(after)), np.nan)  # removed robots stay as blank rows
    u_after[keep] = cut_sim['u_log'][:, after]
    kymo = np.hstack([sim['u_log'][:, before], u_after])[order]
    times = np.concatenate([sim['t'][before], cut_sim['t'][after]])
    lim = np.nanmax(np.abs(kymo - u0)) or 1
    cmap = plt.get_cmap('bwr').copy()
    cmap.set_bad('0.8')
    style = dict(cmap=cmap, vmin=u0 - lim, vmax=u0 + lim, interpolation='nearest')

    fig = plt.figure(figsize=(11, 7.5), constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.3, 1])
    ax = fig.add_subplot(gs[0, :])
    im = ax.imshow(kymo, aspect='auto', origin='lower', extent=[times[0], times[-1], 0, len(order)], **style)
    ax.axvline(sim['t'][-1], color='k', lw=1.5, ls='--')
    ax.text(sim['t'][-1], len(order), f"  cut: {cfg.cut_nodes} robot(s) removed", va='bottom', fontsize=9)
    ax.set_xlabel('t')
    ax.set_ylabel('robot, round the ring\n(bottom → right → top → left)')
    fig.colorbar(im, ax=ax, label='u', pad=0.01)

    gone = net['xy'][~keep]
    soon = min(len(cut_sim['t']) - 1, len(cut_sim['t']) // 10)
    panels = [(sim['u'], net['xy'], f"before the cut (t = {sim['t'][-1]:.3g})"),
              (cut_sim['u_log'][:, soon], cut_net['xy'], f"after (t = {cut_sim['t'][soon]:.3g})"),
              (cut_sim['u'], cut_net['xy'], f"end (t = {cut_sim['t'][-1]:.3g})")]
    for k, (values, xy, title) in enumerate(panels):
        ax = fig.add_subplot(gs[1, k])
        ax.imshow(to_grid(values, xy, cfg.grid_size), origin='lower', **style)
        ax.plot(gone[:, 0] - 1, gone[:, 1] - 1, 'kx', ms=8, mew=2)
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()
    fig.suptitle(f"{model['name']}: ring cut into a horseshoe ({len(keep)} -> {keep.sum()} robots)", fontsize=12)
    plt.show()
    return fig


# === 16. BEHAVIOUR MAP: simulate a grid of kinetic parameters and sort what happens (Pearson-style)
# Uses MODELS[cfg.model].behaviour_map = (x_param, x_values, y_param, y_values). Every point is a
# seeded run (cfg.start_seed, or MAP_SEED if that's None) of length cfg.T, sorted into:
#   dies             patch decays back to the uniform background
#   uniform red      the whole domain switches to another uniform state
#   oscillating      late pattern amplitude still swings by > 5%  (breathing spots, chaos)
#   moving           amplitude steady but the pattern keeps changing  (gliders, rearranging spots)
#   spots / holes / stripes & mixed   settled pattern, by blob roundness (cell 5)
# Linear theory can't predict any of this for Gray-Scott, so this is the only way to see it.
# Gray-Scott also gets the saddle-node line b = √a/2 - a: below it a second (red) uniform state exists.
# With MODELS[...].map_seeded = False (FitzHugh-Nagumo) every point instead starts like your main run (noise) with
# your Du, Dv, and is sorted by what the nodes do at the end (core.MOTION_CLASSES): divergent / uniform / still
# pattern / in step (whole network oscillates as one) / waves / spirals (moving, with rotating centres).
# Cost: len(x_values) × len(y_values) runs - about 10 min for the 6×6 Gray-Scott map on a 50×50 grid.

MAP_SEED = (8, None, shapes.small_grid_check)


MAP_CLASSES = {'dies': '#8a8a85', 'uniform red': '#c9a227', 'oscillating': '#eb6834', 'moving': '#8b5fbf',
               'spots': '#2a78d6', 'holes': '#1baf7a', 'stripes & mixed': '#d6457a'}
CLASS_COLOURS = {**MAP_CLASSES, **{name: style['color'] for name, style in MOTION_CLASSES.items()}}


def classify_run(model, sim, res, background):
    if res['observed'] == 'uniform (no pattern)':
        return 'dies' if abs(sim['u'].mean() - background) < 1e-2 * max(abs(background), 1) else 'uniform red'
    late = res['amplitude'][int(0.7 * len(res['amplitude'])):]
    if late.std() / late.mean() > 0.05:
        return 'oscillating'
    if res['observed'] != 'stationary pattern':
        return 'moving'
    return {'spots': 'spots', 'holes (inverse spots)': 'holes'}.get(res['shape']['type'], 'stripes & mixed')


def behaviour_map(cfg, net, n_steps, diffusion=None):
    spec = MODELS[cfg.model]
    x_name, x_values, y_name, y_values = spec.behaviour_map
    if not spec.map_seeded:  # your start and Du, Dv; sorted by motion (core.classify_motion)
        T = n_steps * cfg.dt
        print(f"Behaviour map: {len(x_values) * len(y_values)} runs, Du = {diffusion['Du']:g}, Dv = {diffusion['Dv']:g}, "
              f"T = {T:g}")
        xy = [(x, y) for y in y_values for x in x_values]
        classes, finals = motion_grid(cfg, net, diffusion, [{**cfg.model_params, x_name: x, y_name: y} for x, y in xy], T)
        rows = []
        for (x, y), kind, u in zip(xy, classes, finals):
            if kind is None:
                print(f"  {x_name}={x:g}, {y_name}={y:g}: skipped - no fixed point to start from")
                continue
            u = np.where(np.abs(u) < 1e3, u, np.nan) if kind == 'divergent' else u  # blown-up nodes left blank
            rows.append({'x': x, 'y': y, 'class': kind, 'u_grid': to_grid(u, net['xy'], cfg.grid_size),
                         'u0': float(np.nanmean(u)) if np.isfinite(u).any() else 0.0, 'n_blobs': None})
            print(f"  {x_name}={x:g}, {y_name}={y:g}: {kind}")
        return (x_name, x_values, y_name, y_values), rows
    cfg_m = replace(cfg, start_seed=cfg.start_seed or MAP_SEED)
    rows = []
    for y in y_values:
        for x in x_values:
            cfg_p = replace(cfg_m, model_params={**cfg.model_params, x_name: x, y_name: y}, Du=None, Dv=None)
            try:
                model_p = build_model(cfg_p)
                diffusion_p = design_diffusion(cfg_p, model_p)
            except ValueError as err:
                print(f"  {x_name}={x:g}, {y_name}={y:g}: skipped - {err}")
                continue
            growth_p = growth_rates(model_p, diffusion_p, net['eigvals'])
            check_timestep(cfg_p, model_p, diffusion_p, net, f" ({x_name}={x:g}, {y_name}={y:g})")
            net_p = {**net, 'initial': initial_state(cfg_p, model_p)}
            sim_p = run(cfg_p, model_p, diffusion_p, net_p, int(round(cfg.T / cfg_p.dt)))
            res_p = analyse(cfg_p, model_p, net_p, sim_p, growth_p)
            kind = classify_run(model_p, sim_p, res_p, seed_background(model_p)[0][0])
            rows.append({'x': x, 'y': y, 'class': kind, 'u_grid': res_p['u_grid'], 'u0': model_p['steady_state'][0],
                         'n_blobs': res_p['shape']['n_blobs']})
            print(f"  {x_name}={x:g}, {y_name}={y:g}: {kind}"
                  + (f" ({res_p['shape']['n_blobs']} blobs)" if kind in ('spots', 'holes') else ''))
    return (x_name, x_values, y_name, y_values), rows


def plot_behaviour_map(cfg, axes_spec, rows):
    x_name, x_values, y_name, y_values = axes_spec
    lookup = {(r['x'], r['y']): r for r in rows}

    # thumbnails: one per run, framed in its class colour, highest y at the top
    fig = plt.figure(figsize=(1.7 * len(x_values) + 2.5, 1.7 * len(y_values) + 0.8), constrained_layout=True)
    gs = GridSpec(len(y_values), len(x_values), figure=fig)
    for i, y in enumerate(reversed(y_values)):
        for j, x in enumerate(x_values):
            ax = fig.add_subplot(gs[i, j])
            ax.set_xticks([])
            ax.set_yticks([])
            if i == len(y_values) - 1:
                ax.set_xlabel(f"{x_name} = {x:g}", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{y_name} = {y:g}", fontsize=9)
            r = lookup.get((x, y))
            if r is None:
                continue
            if not np.isfinite(r['u_grid']).any():  # blew up: nothing to show
                lim = 1
            else:
                lim = max(np.nanmax(np.abs(r['u_grid'] - r['u0'])), 1e-3 * max(abs(r['u0']), 1))
            ax.imshow(r['u_grid'], cmap='bwr', vmin=r['u0'] - lim, vmax=r['u0'] + lim,
                      origin='lower', interpolation='nearest')
            for spine in ax.spines.values():
                spine.set_color(CLASS_COLOURS[r['class']])
                spine.set_linewidth(3)
            ax.set_title(r['class'], fontsize=8, color='0.2')
    from matplotlib.patches import Patch
    present = [c for c in CLASS_COLOURS if any(r['class'] == c for r in rows)]
    fig.legend(handles=[Patch(facecolor='none', edgecolor=CLASS_COLOURS[c], lw=3,
                              label=MOTION_CLASSES[c]['label'] if c in MOTION_CLASSES else c) for c in present],
               loc='outside right upper', frameon=False, fontsize=9)
    fig.suptitle(f"{cfg.model}: final u at the end of the run for each ({x_name}, {y_name})", fontsize=12)
    plt.show()

    # class map in parameter space
    fig2, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    for c in present:
        pts = np.array([(r['x'], r['y']) for r in rows if r['class'] == c])
        ax.scatter(pts[:, 0], pts[:, 1], s=260, marker='s', color=CLASS_COLOURS[c], zorder=3,
                   label=MOTION_CLASSES[c]['label'] if c in MOTION_CLASSES else c)
    if cfg.model == 'gray_scott':  # second uniform state exists below this line
        a = np.linspace(min(y_values), max(y_values), 200)
        ax.plot(np.sqrt(a) / 2 - a, a, color='k', lw=1.5, ls='--', label='saddle-node: b = √a/2 - a')
    current = {**MODELS[cfg.model].params, **cfg.model_params}
    ax.plot(current[x_name], current[y_name], marker='*', ms=16, color='k', mec='w', mew=1.5, zorder=5,
            label='current')
    ax.set_xlim(min(x_values) - 0.6 * np.ptp(x_values) / max(len(x_values) - 1, 1),
                max(x_values) + 0.6 * np.ptp(x_values) / max(len(x_values) - 1, 1))
    ax.set_ylim(min(y_values) - 0.6 * np.ptp(y_values) / max(len(y_values) - 1, 1),
                max(y_values) + 0.6 * np.ptp(y_values) / max(len(y_values) - 1, 1))
    ax.set_xlabel(x_name)
    ax.set_ylabel(y_name)
    ax.set_title(f"{cfg.model}: behaviour map ({cfg.grid_size}×{cfg.grid_size} grid)")
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), frameon=False, fontsize=9)
    plt.show()
    return fig, fig2


def show_repeats(s):
    """Cell 11. Returns (runs, figure)."""
    s = s.simulated()
    runs = repeat_seeds(s.cfg, s.model, s.diffusion, s.net, s.growth, s.n_steps)
    summarise_repeats(s.cfg, runs, s.res)
    return runs, plot_repeats(s.cfg, s.model, s.diffusion, runs, s.res)


def show_target_sweep(s):
    """Cell 12. Returns (rows, figures), or None if Du, Dv are fixed for this model."""
    if not s.diffusion['designed']:
        print(f"Du, Dv are fixed for '{s.cfg.model}' (not designed from a target mode) - skipping the target-mode sweep.")
        return None
    rows = sweep_target_modes(s.cfg, s.model, s.net)
    summarise_sweep(rows)
    return rows, [plot_sweep(s.cfg, rows), plot_sweep_examples(s.cfg, s.model, rows)]


def show_pattern_sweep(s):
    """Cell 13. Returns (rows, figure), or None if the model has no pattern_sweep."""
    if MODELS[s.cfg.model].pattern_sweep is None:
        print(f"No pattern_sweep set for '{s.cfg.model}' in MODELS - skipping the pattern-type sweep.")
        return None
    name, rows = sweep_pattern_type(s.cfg, s.net, s.n_steps)
    return rows, plot_pattern_sweep(s.cfg, name, rows)


def show_seeded(s, plot=True):
    """Cell 14: reuses the main run if it was seeded (cfg.start_seed), otherwise runs its own with DEFAULT_SEED.
    Returns (development, figure)."""
    cfg = s.cfg
    if cfg.start_seed is not None:  # the main run was already seeded
        s = s.simulated()
        seeded_cfg, seeded_net, seeded_sim = cfg, s.net, s.sim
    else:
        seeded_cfg = replace(cfg, start_seed=DEFAULT_SEED)
        seeded_net = {**s.net, 'initial': initial_state(seeded_cfg, s.model)}
        seeded_sim = run(seeded_cfg, s.model, s.diffusion, seeded_net, s.n_steps)
    dev = seed_development(seeded_cfg, s.model, seeded_net, seeded_sim)
    print(f"Seeded start: {dev['outcome']}"
          + (f", front speed ≈ {dev['speed']:.3g}" if np.isfinite(dev['speed']) else ''))
    fig = plot_seed_development(seeded_cfg, s.model, seeded_net, seeded_sim, dev) if plot else None
    return dev, fig


def show_cut_ring(s, cut_nodes=None):
    """Cell 15b: cut_nodes defaults to cfg.cut_nodes. Returns (cut network, its run, figure), or None if 0."""
    cfg = s.cfg if cut_nodes is None else replace(s.cfg, cut_nodes=cut_nodes)
    if cfg.cut_nodes <= 0:
        print("Cut ring skipped: cut_nodes = 0.")
        return None
    s = s.simulated()
    model, net, sim = s.model, s.net, s.sim
    cut_net = cut_ring(cfg, net, sim)
    cut_sim = run(cfg, model, s.diffusion, cut_net, int(round((cfg.cut_T or cfg.T) / cfg.dt)))
    cut_sim['t'] = cut_sim['t'] + sim['t'][-1]  # continue the main run's clock
    print(f"Cut at t = {sim['t'][-1]:.3g}: removed {cfg.cut_nodes} robot(s) -> {cut_net['kept'].sum()} left in "
          f"{cut_net['n_components']} piece(s), mean neighbours {cut_net['mean_degree']:.2f}")
    if cut_net['n_components'] > 1:
        print("WARNING: the cut split the domain into separate pieces - remove fewer robots.")
    return cut_net, cut_sim, plot_cut(cfg, model, net, sim, cut_net, cut_sim)


def show_behaviour_map(s):
    """Cell 16. Returns (axes, rows, figures), or None if the model has no behaviour_map."""
    if MODELS[s.cfg.model].behaviour_map is None:
        print(f"No behaviour_map set for '{s.cfg.model}' in MODELS - skipping the behaviour map.")
        return None
    axes_spec, rows = behaviour_map(s.cfg, s.net, s.n_steps, s.diffusion)
    return axes_spec, rows, plot_behaviour_map(s.cfg, axes_spec, rows)
