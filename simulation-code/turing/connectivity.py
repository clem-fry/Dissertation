"""Old cell 7b: how a small network's modes move along the dispersion relation as links are added."""
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

import parameters
from .core import design_diffusion, growth_rates, mode_eigenvalues, predict_behaviour


# === 7b. CONNECTIVITY: how a small network's modes move along the dispersion relation as links are added
# CONNECTIVITY_NODES robots in a ring ('closed') or a line ('open'), each linked to the `reach` nearest robots on
# either side. The continuous curve depends only on the kinetics and Du, Dv (cells 1-2), so it is the same in every
# panel - connectivity only moves where the network's eigenvalues Λ sit on it. More links push Λ further negative
# (down to -n when every robot is linked to every other), so modes can move into or out of the unstable band.
# Rings have most eigenvalues in equal pairs (a wave going either way round), so many dots sit on top of each other.

CONNECTIVITY_NODES = 4


CONNECTIVITY_CHAIN = 'open'


CONNECTIVITY_REACH = (1, 2, 3, 4, 5)  # closed: up to n // 2 (= fully connected for even n); open: up to n - 1


# CONNECTIVITY_GRAPHS instead compares differently *shaped* networks (set it to None for the reach comparison):
#   line      robots in a row                         ring      line with its ends joined
#   star      one hub linked to everyone else         wheel     star whose outer robots also form a ring
#   bowtie    two triangles sharing a robot (5 only)  house     ring with a roof (4 robots: two triangles sharing a link)
#   k23       2 robots each linked to the other 3 (5 only) - no links within either group
#   fork      line with a branch off the 2nd robot    complete  everyone linked to everyone
#   paw       triangle with a tail
# Names that don't exist at this size are skipped, and so are repeats (4 robots: fork = star, wheel = complete), with
# a note. For 4 robots the list covers all 6 connected networks: line, star, ring, paw, house, complete.
# A hub (star, wheel, bowtie) gives one mode at Λ = -n (the hub against the rest), far from the others.
CONNECTIVITY_GRAPHS = ('line', 'fork', 'star', 'paw', 'ring', 'house', 'bowtie', 'k23', 'wheel', 'complete')


# target_mode to design Du, Dv just for this cell (the peak growth stays cfg.target_growth); None -> the main run's
# Du, Dv. 5 robots only have Λ between 0 and -5, so the unstable band has to sit inside that range to tell the networks
# apart. The band is centred on target_mode and widens with target_growth (Schnakenberg: growth 0.1 -> about 0.5× to
# 1.8× target_mode, growth 0.5 -> about 0.07× to 5.5×), so with growth 0.1, -2 gives a band of about -3.7 to -1.1.
CONNECTIVITY_TARGET_MODE = None  # same Du, Dv as the main run (cfg.target_mode, cfg.target_growth)


# ONE UNSTABLE EIGENVALUE: True -> one Du, Dv shared by every network (same curve, same peak), with the growth rate
# lowered until no network has more than one distinct eigenvalue in the unstable band. Some networks then have exactly
# one unstable eigenvalue and the rest none. The growth used is cfg.target_growth, or 80% of the most allowed -
# whichever is lower. With CONNECTIVITY_TARGET_MODE = 'auto' the peak is also chosen: the Λ that gives the most
# networks exactly one (ties -> the one allowing faster growth). A repeated eigenvalue (×2) is still 2 modes - the
# same shape at two orientations.
CONNECTIVITY_ONE_MODE = True


def chain_laplacian(n, reach, chain='closed'):
    """Laplacian of n robots in a ring / line, each linked to the robots up to `reach` steps away along it."""
    A = np.zeros((n, n))
    for step in range(1, min(reach, n // 2 if chain == 'closed' else n - 1) + 1):
        for k in range(n if chain == 'closed' else n - step):
            A[k, (k + step) % n] = A[(k + step) % n, k] = 1
    return A - np.diag(A.sum(axis=0))


def chain_positions(n, chain):
    """Robots round a circle from the bottom; an open line leaves a gap at the bottom so its ends show."""
    arc = 2 * np.pi * np.arange(n) / n if chain == 'closed' else np.linspace(np.pi / 6, 11 * np.pi / 6, n)
    return np.column_stack([np.sin(arc), -np.cos(arc)])


def small_graph(name, n):
    """(Laplacian, drawing positions) of a named network of n robots - see CONNECTIVITY_GRAPHS."""
    circle = lambda m, start=0: np.column_stack([np.sin(2 * np.pi * (np.arange(m) + start) / m),
                                                 np.cos(2 * np.pi * (np.arange(m) + start) / m)])
    if name in ('bowtie', 'k23') and n != 5:
        raise ValueError(f"'{name}' is only defined for 5 robots")
    if name in ('fork', 'wheel', 'house', 'paw') and n < 4:
        raise ValueError(f"'{name}' needs at least 4 robots")
    if name == 'line':
        edges, pos = [(k, k + 1) for k in range(n - 1)], np.column_stack([np.linspace(-1, 1, n), np.zeros(n)])
    elif name == 'ring':
        edges, pos = [(k, (k + 1) % n) for k in range(n)], circle(n)
    elif name == 'complete':
        edges, pos = [(i, j) for i in range(n) for j in range(i + 1, n)], circle(n)
    elif name in ('star', 'wheel'):  # robot 0 is the hub
        edges = [(0, k) for k in range(1, n)] + ([(k, k % (n - 1) + 1) for k in range(1, n)] if name == 'wheel' else [])
        pos = np.vstack([[0, 0], circle(n - 1, 0.5)])
    elif name == 'fork':  # line 1-2-...-(n-1) with robot 0 branching off robot 2
        edges = [(k, k + 1) for k in range(1, n - 1)] + [(0, 2)]
        pos = np.vstack([[-1 / 3, 0.8], np.column_stack([np.linspace(-1, 1, n - 1), np.zeros(n - 1)])])
    elif name == 'bowtie':  # robot 0 shared by triangles 0-1-2 and 0-3-4
        edges = [(0, 1), (0, 2), (1, 2), (0, 3), (0, 4), (3, 4)]
        pos = np.array([[0, 0], [-1, 0.7], [-1, -0.7], [1, 0.7], [1, -0.7]])
    elif name == 'house' and n == 5:  # square 0-1-2-3, roof 4 on top of 2 and 3
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (2, 4), (3, 4)]
        pos = np.array([[-0.7, -0.8], [0.7, -0.8], [0.7, 0.3], [-0.7, 0.3], [0, 1.1]])
    elif name == 'house':  # ring 0..n-2 with roof n-1 on its top edge (0, n-2); 4 robots -> two triangles (diamond)
        edges = [(k, (k + 1) % (n - 1)) for k in range(n - 1)] + [(0, n - 1), (n - 2, n - 1)]
        pos = np.vstack([circle(n - 1, 0.5), [0, 1.9 if n == 4 else 1.6]])
    elif name == 'paw':  # triangle 0-1-2 with a tail 3, 4, ... hanging from robot 0
        edges = [(0, 1), (0, 2), (1, 2), (0, 3)] + [(k, k + 1) for k in range(3, n - 1)]
        pos = np.vstack([[0, 0.3], [-0.6, 1], [0.6, 1], np.column_stack([np.zeros(n - 3), 0.3 - 0.7 * np.arange(1, n - 2)])])
    elif name == 'k23':  # robots 0, 1 each linked to 2, 3, 4
        edges = [(i, j) for i in (0, 1) for j in (2, 3, 4)]
        pos = np.array([[-0.8, 0.5], [-0.8, -0.5], [0.8, 0.9], [0.8, 0], [0.8, -0.9]])
    else:
        raise ValueError(f"unknown network '{name}'")
    A = np.zeros((n, n))
    for i, j in edges:
        A[i, j] = A[j, i] = 1
    return A - np.diag(A.sum(axis=0)), pos


def connectivity_networks(n, reaches, chain, graphs=None):
    """(label, Laplacian, drawing positions) per network: CONNECTIVITY_GRAPHS by name, or (graphs None) the ring /
    line with each reach."""
    if graphs:
        networks, skipped = [], []
        for name in graphs:
            try:
                L, pos = small_graph(name, n)
            except ValueError as err:
                skipped.append(str(err))
                continue
            # at this size some shapes are the same network (4 robots: fork = star, wheel = complete)
            same = [k for k, (_, L2, _) in enumerate(networks) if np.allclose(np.sort(np.diag(L)), np.sort(np.diag(L2)))
                    and np.allclose(np.linalg.eigvalsh(L), np.linalg.eigvalsh(L2))]
            if same and name in ('line', 'star', 'ring', 'complete'):  # keep the plainer name
                skipped.append(f"'{networks[same[0]][0]}' is the same network as '{name}' for {n} robots")
                networks[same[0]] = (name, L, pos)
            elif same:
                skipped.append(f"'{name}' is the same network as '{networks[same[0]][0]}' for {n} robots")
            else:
                networks.append((name, L, pos))
        if skipped:
            print("Connectivity: skipped - " + "; ".join(skipped))
        return networks
    return [(f"reach {reach}", chain_laplacian(n, reach, chain), chain_positions(n, chain)) for reach in reaches]


def design_at(cfg, model, target_mode, target_growth):
    return design_diffusion(replace(cfg, target_mode=target_mode, target_growth=target_growth, Du=None, Dv=None), model)


def unstable_eigenvalues(model, diffusion, eigvals):
    """The distinct eigenvalues with growth rate > 0 (a repeated one counts once)."""
    return np.unique(np.round(eigvals[growth_rates(model, diffusion, eigvals) > 1e-9], 6))


def one_mode_growth(cfg, model, spectra, target, iterations=30):
    """Largest target_growth, with Du, Dv peaked at Λ = target, at which no network has more than one distinct
    unstable eigenvalue (the unstable band widens as the growth rate rises)."""
    def at_most_one(growth_rate):
        d = design_at(cfg, model, target, growth_rate)
        return all(len(unstable_eigenvalues(model, d, eigvals)) <= 1 for eigvals in spectra)
    low, high = 0.0, 0.99 * float(np.real(parameters.peak_lambda(model['J'], 300)))
    if at_most_one(high):
        return high
    for _ in range(iterations):
        middle = (low + high) / 2
        low, high = (middle, high) if at_most_one(middle) else (low, middle)
    return low


def one_mode_design(cfg, model, spectra, target):
    """(diffusion, peak Λ, most growth allowed) shared by all networks - see CONNECTIVITY_ONE_MODE. target 'auto'
    tries a peak on each network eigenvalue and keeps the one giving the most networks exactly one unstable."""
    every = np.unique(np.round(np.concatenate(spectra), 9))
    best = None
    for t in (every[every < -1e-9] if target == 'auto' else [target]):
        limit = one_mode_growth(cfg, model, spectra, t)
        if limit <= 0:
            continue
        d = design_at(cfg, model, t, min(cfg.target_growth, 0.8 * limit))
        score = (sum(len(unstable_eigenvalues(model, d, eigvals)) == 1 for eigvals in spectra), limit)
        if best is None or score > best[0]:
            best = (score, d, t, limit)
    if best is None:
        raise ValueError(f"no growth rate keeps every network to one unstable eigenvalue with the peak at Λ = {target}")
    return best[1], best[2], best[3]


def connectivity_dispersion(model, diffusion, networks):
    rows = []
    for label, L, pos in networks:
        eigvals = np.linalg.eigvalsh(L)
        leading = mode_eigenvalues(model['J'], diffusion['Du'], diffusion['Dv'], eigvals)[0]
        rows.append({'label': label, 'L': L, 'pos': pos, 'eigvals': eigvals, 'growth': leading.real,
                     'leading': leading, 'degree': -np.diag(L).mean(), 'diffusion': diffusion,
                     'n_unstable_eigenvalues': len(unstable_eigenvalues(model, diffusion, eigvals)),
                     'prediction': predict_behaviour(eigvals, leading)})
    return rows


def plot_connectivity(model, diffusion, rows, chain):
    """Row 1: each network. Row 2: its modes on the dispersion relation. Row 3: all the spectra side by side."""
    n = len(rows[0]['eigvals'])
    lowest = min(row['eigvals'].min() for row in rows) * 1.05
    Lambda = np.unique(np.concatenate([np.linspace(lowest, 0, 400), -np.geomspace(1e-4, abs(lowest) + 1e-4, 400)]))
    lam = mode_eigenvalues(model['J'], diffusion['Du'], diffusion['Dv'], Lambda)[0]
    complex_pair = np.abs(lam.imag) > 1e-9
    dots = np.concatenate([row['growth'] for row in rows])
    top = max(lam.real.max(), dots.max())
    bottom = min(dots.min(), lam.real[complex_pair].min() if complex_pair.any() else np.inf)
    if top > 0:
        bottom = max(bottom, -3 * top)
    span = (top if top > 0 else 0.2 * abs(bottom)) - bottom
    unstable_band = dict(where=lam.real > 0, color='tab:red', alpha=0.1, lw=0)
    peak = Lambda[np.argmax(lam.real)]

    fig = plt.figure(figsize=(2.3 * len(rows) + 1, 9.5), constrained_layout=True)
    gs = GridSpec(3, len(rows), figure=fig, height_ratios=[0.9, 1.6, 1.3])
    for k, row in enumerate(rows):
        unstable = row['growth'] > 1e-9
        pos = row['pos']
        ax = fig.add_subplot(gs[0, k])
        for i, j in zip(*np.nonzero(np.triu(row['L'], k=1))):
            ax.plot(*pos[[i, j]].T, color='0.6', lw=1, zorder=1)
        ax.scatter(*pos.T, s=40, color='k', zorder=2)
        ax.set_aspect('equal')
        ax.margins(0.15)
        ax.set_axis_off()
        ax.set_title(f"{row['label']}: {row['degree']:.3g} neighbours", fontsize=10)

        ax = fig.add_subplot(gs[1, k])
        ax.fill_between(Lambda, 0, 1, transform=ax.get_xaxis_transform(), **unstable_band)
        ax.plot(Lambda, lam.real, color='0.6', lw=1.5)
        ax.plot(Lambda, np.where(complex_pair, lam.real, np.nan), color='tab:orange', lw=2.5)
        ax.scatter(row['eigvals'], row['growth'], c=np.where(unstable, 'tab:red', 'tab:blue'), s=24, zorder=3)
        oscillatory = unstable & (np.abs(row['leading'].imag) > 1e-9)
        ax.scatter(row['eigvals'][oscillatory], row['growth'][oscillatory], s=70, facecolors='none',
                   edgecolors='k', zorder=4)
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xlim(lowest, -0.02 * lowest)
        ax.set_ylim(bottom - 0.05 * span, bottom + 1.1 * span)
        ax.set_xlabel('Λ')
        if k == 0:
            ax.set_ylabel('Growth rate Re(λ)')
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(f"{row['n_unstable_eigenvalues']} unstable eigenvalue(s)\n({unstable.sum()} of {n} modes)",
                     fontsize=10)

    ax = fig.add_subplot(gs[2, :])
    ax.fill_between(Lambda, 0, 1, transform=ax.get_xaxis_transform(), label='unstable band', **unstable_band)
    for k, row in enumerate(rows):
        unstable = row['growth'] > 1e-9
        ax.scatter(row['eigvals'], np.full(n, k), c=np.where(unstable, 'tab:red', 'tab:blue'), s=30, zorder=3)
        values, counts = np.unique(np.round(row['eigvals'], 6), return_counts=True)
        for value, count in zip(values[counts > 1], counts[counts > 1]):  # repeated eigenvalues sit on one dot
            ax.annotate(f"×{count}", (value, k), xytext=(0, 6), textcoords='offset points', ha='center',
                        va='bottom', fontsize=8, color='0.3')
    ax.scatter([], [], color='tab:red', s=30, label='unstable mode')
    ax.scatter([], [], color='tab:blue', s=30, label='decaying mode')
    ax.set_xlim(lowest, -0.02 * lowest)
    ax.set_yticks(range(len(rows)), [row['label'] for row in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlabel('Laplacian eigenvalue Λ')
    ax.set_title('Where each network puts its modes')
    ax.legend(fontsize=9, loc='upper left', bbox_to_anchor=(1.005, 1))  # outside: every corner can hold a mode
    layout = 'networks' if 'reach' not in rows[0]['label'] else 'a ring' if chain == 'closed' else 'a line'
    fig.suptitle(f"{model['name']}: {n} robots in {layout}  |  Du = {diffusion['Du']:.3g}, Dv = {diffusion['Dv']:.3g}  "
                 f"|  peak λ = {lam.real.max():.2g} at Λ = {peak:.3g}  (orange: complex pair)", fontsize=12)
    plt.show()
    return fig


def show_connectivity(s, nodes=CONNECTIVITY_NODES, chain=CONNECTIVITY_CHAIN, reach=CONNECTIVITY_REACH,
                      graphs=CONNECTIVITY_GRAPHS, target_mode=CONNECTIVITY_TARGET_MODE, one_mode=CONNECTIVITY_ONE_MODE):
    """The arguments default to the CONNECTIVITY_ settings above, e.g. show_connectivity(s, nodes=5, graphs=None).
    Returns (rows, figure)."""
    cfg, model, diffusion = s.cfg, s.model, s.diffusion
    networks = connectivity_networks(nodes, reach, chain, graphs)
    connectivity_diffusion = diffusion
    try:  # a model whose Du, Dv can't be designed (fixed in MODELS, e.g. gray_scott) falls back to the main run's
        if not diffusion['designed']:
            raise ValueError(f"{cfg.model} uses fixed Du, Dv, so this cell can't redesign them")
        if one_mode:
            connectivity_diffusion, peak, most = one_mode_design(
                cfg, model, [np.linalg.eigvalsh(L) for _, L, _ in networks],
                cfg.target_mode if target_mode is None else target_mode)
            print(f"One unstable eigenvalue at most: peak at Λ = {peak:.3g}, growth "
                  f"{min(cfg.target_growth, 0.8 * most):.3g} (at most {most:.3g} allowed), "
                  f"Du = {connectivity_diffusion['Du']:.3g}, Dv = {connectivity_diffusion['Dv']:.3g}")
        elif target_mode == 'auto':
            raise ValueError("CONNECTIVITY_TARGET_MODE = 'auto' only works with CONNECTIVITY_ONE_MODE = True")
        elif target_mode is not None:
            connectivity_diffusion = design_at(cfg, model, target_mode, cfg.target_growth)
    except ValueError as err:
        if one_mode or target_mode is not None:
            print(f"Connectivity: {err} - showing the main run's Du = {diffusion['Du']:.3g}, "
                  f"Dv = {diffusion['Dv']:.3g} instead.")
    rows = connectivity_dispersion(model, connectivity_diffusion, networks)
    for row in rows:
        print(f"{row['label']}: {row['degree']:.3g} neighbours, Λ from {row['eigvals'].min():.3g} to "
              f"{np.sort(row['eigvals'])[-2]:.3g}, {row['n_unstable_eigenvalues']} unstable eigenvalue(s) "
              f"({(row['growth'] > 1e-9).sum()} modes) -> {row['prediction']}")
    return rows, plot_connectivity(model, connectivity_diffusion, rows, chain)
