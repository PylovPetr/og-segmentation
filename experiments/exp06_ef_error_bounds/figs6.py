"""Рисунки 3.4, 3.5 и график корреляционной функции (оформление как у рисунка 2.1)."""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

_f = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((x for x in ('Times New Roman', 'Liberation Serif', 'DejaVu Serif') if x in _f), 'serif')
plt.rcParams.update({'font.family': FONT, 'font.size': 11, 'mathtext.fontset': 'custom', 'mathtext.rm': FONT,
                     'mathtext.it': FONT + ':italic', 'svg.fonttype': 'none', 'pdf.fonttype': 42,
                     'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False})
COMMA = FuncFormatter(lambda v, p: f'{v:g}'.replace('.', ','))
COLORS = {2.0: '#1b9e77', 5.0: '#d95f02', 10.0: '#7570b3'}


def _save(fig, out, name):
    for ext in ('svg', 'png'):
        fig.savefig(os.path.join(out, f'{name}.{ext}'), dpi=600 if ext == 'png' else None, bbox_inches='tight')
    if FONT != 'Times New Roman':
        p = os.path.join(out, f'{name}.svg')
        s = open(p, encoding='utf-8').read().replace(f"font-family: '{FONT}'", "font-family: 'Times New Roman', serif")
        open(p, 'w', encoding='utf-8').write(s)
    plt.close(fig)


def fig_3_4(rows, out):
    grid = 'iso1' if any(r['grid'] == 'iso1' for r in rows) else 'native'
    rows = [r for r in rows if r['grid'] == grid]
    sbs = sorted({r['sigma_b'] for r in rows})
    fig, axes = plt.subplots(1, len(sbs), figsize=(6.5, 2.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, sb, let in zip(axes, sbs, 'абвг'):
        for L in sorted({r['L_kor'] for r in rows}):
            for model, ls, mk in (('bnd', '-', 'o'), ('ind', '--', 's')):
                th = sorted({r['theta_c'] for r in rows})
                y = []
                for t in th:
                    rs = [r[f'ratio_{model}_FV'] for r in rows if r['sigma_b'] == sb and r['theta_c'] == t
                          and (r['L_kor'] == L or t == 1.0)]
                    y.append(np.nanmedian(rs) if rs else np.nan)
                ax.plot(th, y, ls=ls, marker=mk, ms=3.5, lw=1.0, color=COLORS.get(L, 'k'))
        ax.axhline(1.0, color='0.4', lw=0.6, ls=':')
        ax.set_yscale('log'); ax.yaxis.set_major_formatter(COMMA); ax.xaxis.set_major_formatter(COMMA)
        ax.set_xlabel('θ$_{\\mathrm{с}}$')
        ax.text(0.5, -0.27, let, transform=ax.transAxes, ha='center', va='top', fontsize=12)
    axes[0].set_ylabel('σ$_{\\mathrm{эмп}}$ / σ$_{\\mathrm{ан}}$ (ФВ)')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COLORS[L], lw=1.2, label=f'$L$' + '$_{\\mathrm{кор}}$' + f' = {L:g} мм') for L in sorted(COLORS)]
    h += [Line2D([], [], color='k', ls='-', marker='o', ms=3.5, lw=1, label='(3.35)'),
          Line2D([], [], color='k', ls='--', marker='s', ms=3.5, lw=1, label='(3.27)')]
    fig.legend(handles=h, loc='upper center', ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.08))
    _save(fig, out, 'Рисунок_3.4')


def fig_3_5(srows, out):
    grid = 'iso1' if any(r['grid'] == 'iso1' for r in srows) else 'native'
    rs = [r for r in srows if r['grid'] == grid]
    hs = sorted({r['h_mm'] for r in rs})
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    q = lambda k: np.array([np.percentile([r[k] for r in rs if r['h_mm'] == h], [25, 50, 75]) for h in hs])
    ex_, f37, f38 = q('dFV_exact_pp'), q('dFV_337_pp'), q('dFV_338_pp')
    ax.errorbar(hs, ex_[:, 1], yerr=[ex_[:, 1] - ex_[:, 0], ex_[:, 2] - ex_[:, 1]], fmt='o', ms=4, color='k',
                capsize=2, lw=0.8, label='по маскам')
    ax.plot(hs, f37[:, 1], '-', color='#d95f02', lw=1.2, label='(3.37)')
    ax.plot(hs, f38[:, 1], '--', color='#1b9e77', lw=1.2, label='(3.38)')
    ax.axhline(0, color='0.6', lw=0.5); ax.axvline(0, color='0.6', lw=0.5)
    ax.set_xlabel('$h$, мм'); ax.set_ylabel('ΔФВ, п. п.')
    ax.xaxis.set_major_formatter(COMMA); ax.yaxis.set_major_formatter(COMMA)
    ax.legend(frameon=False, fontsize=9)
    _save(fig, out, 'Рисунок_3.5')


def fig_corr(prm, out):
    t = np.array(prm['corr_t']); c = np.array([np.nan if v is None else v for v in prm['corr']])
    L = prm['L_kor']
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.plot(t, c, 'o', ms=3, color='k', label='эмпирическая')
    tt = np.linspace(0, t.max(), 200)
    ax.plot(tt, np.exp(-tt ** 2 / (2 * L * L)), '-', color='#d95f02', lw=1.2, label='аппроксимация')
    ax.axhline(0, color='0.6', lw=0.5)
    ax.set_xlabel('$t$, мм'); ax.set_ylabel('корреляция остатков')
    ax.xaxis.set_major_formatter(COMMA); ax.yaxis.set_major_formatter(COMMA)
    ax.legend(frameon=False, fontsize=9)
    _save(fig, out, 'Рисунок_корреляция')
