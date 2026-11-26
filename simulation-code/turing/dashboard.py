"""Old cells 6-7: the printed summary, the dashboard and the dispersion relation."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

from .core import chain_type, mode_eigenvalues, to_grid, wavelength


# === 6. SUMMARY

def summary(cfg, model, diffusion, net, res, prediction, leading):
    kinetic = ', '.join(f'{k}={v:g}' for k, v in model['params'].items())
    u0, v0 = model['steady_state']
    designed = diffusion['designed'] and cfg.target_mode is not None

    def row(name, target, predicted, measured, fmt='.3f'):
        t = f'{target:{fmt}}' if target is not None else '-'
        return f"  {name:<20}{t:>10}{predicted:>14{fmt}}{measured:>12{fmt}}"

    print('\n' + '=' * 60)
    print(f"  Model        {model['name']} ({kinetic})")
    print(f"  Start        u0 = {u0:.4g}, v0 = {v0:.4g}  ({model['kind']})")
    for u_s, v_s in model['stable_states'] if model['start'] == 'saddle' else []:
        print(f"  Stable state u = {u_s:.4g}, v = {v_s:.4g}")
    print(f"  Jacobian     {np.array2string(model['J'], precision=3, separator=', ')}")
    critical = (f", critical {diffusion['critical_sigma']:.2f}" if np.isfinite(diffusion['critical_sigma']) else '')
    print(f"  Diffusion    Du = {diffusion['Du']:.4g}, Dv = {diffusion['Dv']:.4g}  "
          f"(σ = {diffusion['sigma']:.2f}{critical}, {'designed' if diffusion['designed'] else 'fixed'})")
    irregular = ', '.join(f"{name} {getattr(cfg, name):g}" for name in ('position_jitter', 'missing_nodes', 'edge_dropout')
                          if getattr(cfg, name) > 0)
    print(f"  Network      {len(net['xy'])} nodes, {net['mean_degree']:.1f} neighbours on average"
          + (f"  (irregular: {irregular})" if irregular else ''))
    if chain_type(cfg):
        print(f"               {chain_type(cfg)} chain: threshold {cfg.threshold} -> linked to {max(1, int(cfg.threshold))} "
              "robot(s) each side along the line (only whole numbers matter: 1.1-1.9 are all 1)")
    print(f"  Run          T = {cfg.T:.3g}, dt = {cfg.dt:.3g}{' (auto)' if cfg.auto_dt else ''} "
          f"-> {int(round(cfg.T / cfg.dt))} iterations")
    print('-' * 60)
    print(f"  {'':<20}{'target':>10}{'prediction':>14}{'measured':>12}")
    print(row('Dominant mode Λ', cfg.target_mode if designed else None, res['predicted_mode'], res['measured_mode']))
    print(row('Growth rate λ', cfg.target_growth if designed else None, res['predicted_growth'], res['measured_growth']))
    print(row('Wavelength 2π/√-Λ', wavelength(cfg.target_mode) if designed else None,
              wavelength(res['predicted_mode']), wavelength(res['measured_mode']), '.2f'))
    print('-' * 60)
    unstable = leading.real > 1e-9
    max_imag = np.abs(leading.imag[unstable]).max() if unstable.any() else 0
    print(f"  Unstable modes          {res['unstable_modes']} of {len(net['eigvals'])}"
          f"  (max |Im λ| among them: {max_imag:.3g})")
    print(f"  GFT spectral centroid   {res['spectral_centroid']:.3f}")
    if 'dct_wavelength' in res:
        print(f"  DCT strongest wavelength {res['dct_wavelength']} grid units")
    print('-' * 60)
    print(f"  Predicted (linear)      {prediction}")
    print(f"  Observed (simulation)   {res['observed']}")
    print(f"  Late |du/dt| / std(u)   {res['relative_rate']:.2e} per unit time")
    shape = res['shape']
    print(f"  Pattern type            {shape['type']}  (roundness {shape['roundness']:.2f}, "
          f"{shape['n_blobs']} blobs, minority phase {shape['minority_fraction']:.0%} of nodes)")
    print('=' * 60 + '\n')


# === 7. DASHBOARD

def plot_dispersion(ax, cfg, model, diffusion, net, growth, res, leading):
    """Growth rate of every Laplacian mode: the continuous curve, the network's own modes (red = unstable),
    and the target and measured dominant modes."""
    eigvals = net['eigvals']
    show_target = diffusion['designed'] and cfg.target_mode is not None
    # extra points near Λ = 0, where the curve dips sharply while the eigenvalues are a complex pair
    Lambda = np.unique(np.concatenate([np.linspace(eigvals.min() * 1.05, 0, 400),
                                       -np.geomspace(1e-4, abs(eigvals.min()) * 1.05 + 1e-4, 400)]))
    lam = mode_eigenvalues(model['J'], diffusion['Du'], diffusion['Dv'], Lambda)[0]
    complex_pair = np.abs(lam.imag) > 1e-9
    ax.plot(Lambda, lam.real, color='0.6', lw=1.5, label='continuous')
    if complex_pair.any():
        ax.plot(Lambda, np.where(complex_pair, lam.real, np.nan), color='tab:orange', lw=2.5,
                label='complex pair (Re λ: decaying oscillation)' if lam.real[complex_pair].max() < 0
                else 'complex pair (Re λ: oscillation)')
    ax.scatter(eigvals, growth, c=np.where(growth > 0, 'tab:red', 'tab:blue'), s=14, zorder=3,
               label='network modes')
    oscillatory = (growth > 0) & (np.abs(leading.imag) > 1e-9)
    if oscillatory.any():
        ax.scatter(eigvals[oscillatory], growth[oscillatory], s=60, facecolors='none', edgecolors='k',
                   zorder=4, label='oscillatory (Im λ ≠ 0)')
    ax.axhline(0, color='k', lw=0.8)
    if show_target:
        ax.axvline(cfg.target_mode, color='tab:green', ls='--', label=f'target Λ_m = {cfg.target_mode}')
    ax.axvline(res['measured_mode'], color='tab:purple', ls=':', lw=2,
               label=f"measured Λ = {res['measured_mode']:.2f}")
    dip = lam.real[complex_pair].min() if complex_pair.any() else np.inf  # always show the complex section
    if growth.max() > 0:
        top = growth.max()
        bottom = min(max(growth.min(), -3 * top), dip)
        ax.set_ylim(bottom - 0.05 * (top - bottom), 1.5 * top)
    else:  # every mode decays: show them all, with some room above zero
        bottom = min(growth.min(), dip)
        ax.set_ylim(1.1 * bottom, -0.2 * bottom)
    ax.set_xlabel('Laplacian eigenvalue Λ')
    ax.set_ylabel('Growth rate Re(λ)')
    ax.set_title('Dispersion relation (red = unstable)')
    ax.legend(fontsize=9, loc='lower left')


def dashboard(cfg, model, diffusion, net, sim, growth, res, leading):
    eigvals = net['eigvals']
    u0 = model['steady_state'][0]
    show_target = diffusion['designed'] and cfg.target_mode is not None

    fig = plt.figure(figsize=(15, 9), constrained_layout=True)
    gs = GridSpec(3, cfg.n_snapshots, figure=fig, height_ratios=[1, 1.6, 1.6])
    half = cfg.n_snapshots // 2

    def show_pattern(ax, values, title):
        # diverging colours centred on the steady state: red = above u0, blue = below
        lim = np.nanmax(np.abs(values - u0)) or 1
        im = ax.imshow(values, cmap='bwr', vmin=u0 - lim, vmax=u0 + lim,
                       origin='lower', interpolation='nearest')
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()
        return im

    # row 1: pattern forming over time
    for k, i in enumerate(np.linspace(0, len(sim['t']) - 1, cfg.n_snapshots).astype(int)):
        show_pattern(fig.add_subplot(gs[0, k]), to_grid(sim['u_log'][:, i], net['xy'], cfg.grid_size),
                     f"t = {sim['t'][i]:.3g}")

    # final pattern
    ax = fig.add_subplot(gs[1, :half])
    im = show_pattern(ax, res['u_grid'], f"Final pattern u (centred on the starting {model['kind'].split(' (')[0]})")
    fig.colorbar(im, ax=ax, shrink=0.85)

    # dispersion relation: which modes should grow (also drawn on its own below)
    plot_dispersion(fig.add_subplot(gs[1, half:]), cfg, model, diffusion, net, growth, res, leading)

    # graph Fourier spectrum of the final pattern
    ax = fig.add_subplot(gs[2, :half])
    unstable = eigvals[growth > 0]
    if unstable.size:
        ax.axvspan(unstable.min(), unstable.max(), color='tab:red', alpha=0.1, label='unstable band')
    ax.vlines(eigvals, 0, res['power'], color='tab:purple', lw=1.5)
    if show_target:
        ax.axvline(cfg.target_mode, color='tab:green', ls='--', label='target Λ_m')
    ax.set_xlabel('Laplacian eigenvalue Λ')
    ax.set_ylabel('Fraction of power')
    ax.set_title('Graph Fourier spectrum of final u')
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=9)

    # pattern amplitude over time vs linear theory
    ax = fig.add_subplot(gs[2, half:])
    t, amp, w = sim['t'], res['amplitude'], res['window']
    ax.semilogy(t, amp, color='k', lw=1.5, label='std(u) across nodes')
    if w is not None:
        t0, a0 = t[w][0], amp[w][0]
        ax.semilogy(t[w], a0 * np.exp(res['predicted_growth'] * (t[w] - t0)), color='tab:red', ls='--',
                    label=f"theory λ = {res['predicted_growth']:.3g}")
        ax.semilogy(t[w], a0 * np.exp(res['measured_growth'] * (t[w] - t0)), color='tab:purple', ls=':',
                    lw=2, label=f"fit λ = {res['measured_growth']:.3g}")
    ax.set_xlabel('time')
    ax.set_ylabel('pattern amplitude')
    ax.set_title(f"Growth of the pattern  →  {res['observed']}, {res['shape']['type']}", fontsize=10)
    ax.legend(fontsize=9)

    fig.suptitle(f"{model['name']}  |  Du = {diffusion['Du']:.3g}, Dv = {diffusion['Dv']:.3g}  |  "
                 f"{len(net['xy'])} nodes, threshold {cfg.threshold}", fontsize=13)
    plt.show()
    return fig


def show_summary(s):
    s = s.simulated()
    summary(s.cfg, s.model, s.diffusion, s.net, s.res, s.prediction, s.leading)


def show_dashboard(s):
    s = s.simulated()
    return dashboard(s.cfg, s.model, s.diffusion, s.net, s.sim, s.growth, s.res, s.leading)


def show_dispersion(s):
    """The dispersion relation in its own figure, e.g. for a report: show_dispersion(s).savefig('dispersion.png')"""
    s = s.simulated()
    model, diffusion, net = s.model, s.diffusion, s.net
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    plot_dispersion(ax, s.cfg, model, diffusion, net, s.growth, s.res, s.leading)
    ax.set_title(f"{model['name']}: dispersion relation (red = unstable)\nDu = {diffusion['Du']:.3g}, "
                 f"Dv = {diffusion['Dv']:.3g}, {len(net['xy'])} nodes, {net['mean_degree']:.1f} neighbours on average",
                 fontsize=11)
    plt.show()
    return fig
