"""Old cells 9-10: where in a plane of two kinetic parameters the model (and this network) can pattern."""
import matplotlib.pyplot as plt
import numpy as np

import parameters
from .config import MODELS
from .core import mode_eigenvalues, numerical_jacobian


# === 9. PARAMETER PLANE: where can this model make Turing patterns?
# For each pair of kinetic parameters: find the fixed point, linearise, and classify it.
#   unstable           tr J > 0 or det J < 0  -> oscillates (Hopf) or runs away; no Turing pattern
#   stable, no Turing  stable but fu <= 0     -> activator doesn't self-activate, no Dv/Du helps
#   Turing possible    stable and fu > 0      -> patterns once Dv/Du exceeds the critical ratio σc
# Dashed line: spiral (damped oscillation) vs node.  Thin grey lines: critical σc = Dv/Du needed.

REGION_COLOURS = ['#8a8a85', '#eb6834', '#2a78d6']  # stable no Turing, unstable, Turing possible


def classify_parameter_plane(cfg, resolution=150):
    spec = MODELS[cfg.model]
    x_name, x_range, y_name, y_range = spec.param_plane
    xs = np.linspace(*x_range, resolution)
    ys = np.linspace(*y_range, resolution)

    region = np.full((resolution, resolution), np.nan)
    fields = {name: np.full((resolution, resolution), np.nan)
              for name in ('u0', 'trace', 'det', 'fu', 'sigma_c')}
    fields['J'] = np.full((resolution, resolution, 2, 2), np.nan)

    def solve(f, g, guesses):
        for guess in guesses:
            try:
                x = parameters.find_steady_state(f, g, initial_guess=guess)
            except (RuntimeError, ZeroDivisionError, FloatingPointError):
                continue
            if np.isfinite(x).all():
                return x
        return None

    row_start = spec.guess
    for i, y in enumerate(ys):
        previous = row_start
        for j, x in enumerate(xs):
            f, g = spec.factory(**{**spec.params, **cfg.model_params, x_name: x, y_name: y})
            # the fixed point moves smoothly, so start from the neighbouring solution
            solution = solve(f, g, [previous, spec.guess])
            if solution is None:
                continue
            u0, v0 = previous = solution
            if j == 0:
                row_start = solution
            J = numerical_jacobian(f, g, u0, v0)
            if not np.isfinite(J).all():
                continue

            tr, det, fu = np.trace(J), np.linalg.det(J), J[0, 0]
            stable = tr < 0 and det > 0
            region[i, j] = 0 if (stable and fu <= 0) else 1 if not stable else 2
            fields['u0'][i, j], fields['trace'][i, j], fields['det'][i, j], fields['fu'][i, j] = u0, tr, det, fu
            fields['J'][i, j] = J
            if region[i, j] == 2:
                fields['sigma_c'][i, j] = np.real(parameters.critical_ratio(J))

    return xs, ys, region, fields, (x_name, y_name)


def plot_parameter_plane(cfg, xs, ys, region, fields, names):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    x_name, y_name = names
    X, Y = np.meshgrid(xs, ys)

    fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
    ax.pcolormesh(X, Y, region, cmap=ListedColormap(REGION_COLOURS), vmin=0, vmax=2,
                  alpha=0.35, shading='auto', linewidth=0)

    # region boundaries
    ax.contour(X, Y, fields['trace'], levels=[0], colors=REGION_COLOURS[1], linewidths=2)
    ax.contour(X, Y, np.where(fields['trace'] < 0, fields['fu'], np.nan), levels=[0],
               colors=REGION_COLOURS[2], linewidths=2)
    ax.contour(X, Y, fields['trace'] ** 2 - 4 * fields['det'], levels=[0],
               colors='0.25', linestyles='--', linewidths=1)

    # how much faster the inhibitor must diffuse
    levels = [l for l in (5, 10, 20, 50, 100) if np.nanmin(fields['sigma_c']) < l < np.nanmax(fields['sigma_c'])]
    if levels:
        cs = ax.contour(X, Y, fields['sigma_c'], levels=levels, colors='0.45', linewidths=0.7)
        ax.clabel(cs, fmt=lambda s: f'σc={s:g}', fontsize=8)

    # current parameters
    current = {**MODELS[cfg.model].params, **cfg.model_params}
    ax.plot(current[x_name], current[y_name], marker='*', ms=16, color='k', mec='w', mew=1.5, zorder=5)
    ax.annotate(f"current ({x_name}={current[x_name]:g}, {y_name}={current[y_name]:g})",
                (current[x_name], current[y_name]), xytext=(8, 8), textcoords='offset points', fontsize=9)

    # direct labels at the centre of each region
    for code, text in enumerate(['stable,\nno Turing', 'unstable\n(Hopf or saddle)', 'Turing\npossible']):
        mask = region == code
        if mask.sum() > 0.02 * mask.size:
            ax.text(X[mask].mean(), Y[mask].mean(), text, ha='center', va='center', fontsize=10,
                    color='0.15', weight='bold')

    ax.legend(handles=[Patch(color=c, alpha=0.5, label=l) for c, l in
                       zip(REGION_COLOURS, ['stable, no Turing', 'unstable (Hopf / saddle)', 'Turing possible'])]
                      + [plt.Line2D([], [], color='0.25', ls='--', label='spiral | node'),
                         plt.Line2D([], [], color='0.45', lw=0.7, label='critical Dv/Du')],
              loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=9, frameon=False)
    ax.set_xlabel(x_name)
    ax.set_ylabel(y_name)
    ax.set_title(f"{cfg.model}: behaviour of the fixed point across ({x_name}, {y_name})")
    plt.show()
    return fig


# === 10. PARAMETER PLANE WITH DIFFUSION: where does *this* network, with *these* Du, Dv, pattern?
# Same (x, y) grid as cell 9, but now every Laplacian mode of the actual network is checked
# with the current Du, Dv. Only the discrete eigenvalues count, so this can differ from cell 9's
# "Turing possible" region: a narrow unstable band can fall between the network's modes.
# Contours: predicted wavelength 2π/√-Λ of the fastest-growing mode.

OUTCOME_COLOURS = ['#8a8a85', '#eb6834', '#2a78d6', '#1baf7a']


OUTCOME_LABELS = ['no pattern', 'unstable without diffusion', 'stationary Turing pattern',
                  'oscillating pattern (Im λ ≠ 0)']


def classify_with_diffusion(diffusion, net, region, fields, tol=1e-9):
    Lambda = net['eigvals']
    lam = mode_eigenvalues(fields['J'][..., None, :, :], diffusion['Du'], diffusion['Dv'], Lambda)[0]
    growth_re = np.where(np.isfinite(lam.real), lam.real, -np.inf)

    fastest = np.argmax(growth_re, axis=-1)
    max_growth = np.take_along_axis(growth_re, fastest[..., None], axis=-1)[..., 0]
    oscillating = ((growth_re > tol) & (np.abs(lam.imag) > tol)).any(axis=-1)

    outcome = np.full(region.shape, np.nan)
    outcome[region == 1] = 1
    stable = np.isin(region, (0, 2))
    outcome[stable & (max_growth <= tol)] = 0
    outcome[stable & (max_growth > tol) & ~oscillating] = 2
    outcome[stable & (max_growth > tol) & oscillating] = 3

    fastest_mode = Lambda[fastest]
    with np.errstate(invalid='ignore', divide='ignore'):
        wavelength_map = np.where(outcome == 2, 2 * np.pi / np.sqrt(-fastest_mode), np.nan)
    return outcome, wavelength_map, np.where(np.isfinite(max_growth), max_growth, np.nan)


def plot_diffusion_plane(cfg, diffusion, n_nodes, xs, ys, outcome, wavelength_map, names):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    x_name, y_name = names
    X, Y = np.meshgrid(xs, ys)

    fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
    ax.pcolormesh(X, Y, outcome, cmap=ListedColormap(OUTCOME_COLOURS), vmin=0, vmax=3,
                  alpha=0.35, shading='auto', linewidth=0)

    if np.isfinite(wavelength_map).any():
        lo, hi = np.nanpercentile(wavelength_map, [5, 95])
        levels = np.unique(np.round(np.linspace(lo, hi, 5), 1))
        if levels.size > 1:
            cs = ax.contour(X, Y, wavelength_map, levels=levels, colors='0.35', linewidths=0.8)
            ax.clabel(cs, fmt=lambda w: f'ℓ={w:g}', fontsize=8)

    current = {**MODELS[cfg.model].params, **cfg.model_params}
    ax.plot(current[x_name], current[y_name], marker='*', ms=16, color='k', mec='w', mew=1.5, zorder=5)
    ax.annotate('current', (current[x_name], current[y_name]), xytext=(8, 8),
                textcoords='offset points', fontsize=9)

    for code, text in enumerate(OUTCOME_LABELS):
        mask = outcome == code
        if mask.sum() > 0.02 * mask.size:
            ax.text(X[mask].mean(), Y[mask].mean(), text.replace(' (', '\n('), ha='center', va='center',
                    fontsize=10, color='0.15', weight='bold')

    present = [code for code in range(4) if (outcome == code).any()]
    ax.legend(handles=[Patch(color=OUTCOME_COLOURS[c], alpha=0.5, label=OUTCOME_LABELS[c]) for c in present]
                      + [plt.Line2D([], [], color='0.35', lw=0.8, label='predicted wavelength ℓ')],
              loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=9, frameon=False)
    ax.set_xlabel(x_name)
    ax.set_ylabel(y_name)
    ax.set_title(f"{cfg.model} with diffusion: Du = {diffusion['Du']:.3g}, Dv = {diffusion['Dv']:.3g}, "
                 f"{n_nodes}-node network")
    plt.show()
    return fig


def show_parameter_plane(s, with_diffusion=True):
    """Cell 9's map, then (with_diffusion) cell 10's for this network and Du, Dv. Returns (plane, figures), or None
    if the model has no param_plane."""
    cfg = s.cfg
    if MODELS[cfg.model].param_plane is None:
        print(f"No param_plane set for '{cfg.model}' in MODELS - skipping the parameter-plane map.")
        return None
    plane = classify_parameter_plane(cfg)
    figs = [plot_parameter_plane(cfg, *plane)]
    if with_diffusion:
        xs, ys, region, fields, names = plane
        outcome, wavelength_map, max_growth_map = classify_with_diffusion(s.diffusion, s.net, region, fields)
        figs.append(plot_diffusion_plane(cfg, s.diffusion, len(s.net['xy']), xs, ys, outcome, wavelength_map, names))
    return plane, figs
