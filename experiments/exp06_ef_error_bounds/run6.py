"""Запуск экспериментов статьи 6 (раздел 3.6, гипотезы Г3.6.3а, Г3.6.3б).

python run6.py --workers 4
python run6.py --quick            # проверка установки, несколько минут
"""
import argparse
import csv
import json
import math
import os
import platform
import sys
import time

import numpy as np

import data6 as dd
import exp6 as ex

ROOT = os.environ.get("OG_DATA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys and not isinstance(r[k], (np.ndarray, list, dict)):
                keys.append(k)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in keys})


def even(lst, n):
    if n is None or n >= len(lst):
        return lst
    idx = np.unique(np.linspace(0, len(lst) - 1, n).round().astype(int))
    return [lst[i] for i in idx]


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return '–'
    return f'{x:.{d}f}'.replace('.', ',')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--acdc', default=os.path.join(ROOT, 'ACDC'))
    ap.add_argument('--mms', default=os.path.join(ROOT, 'MMS'))
    ap.add_argument('--out', default='results')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--skip', default='', help='через запятую: e1,e2,e3')
    ap.add_argument('--n-mc', type=int, default=300)
    ap.add_argument('--n-mc-iso', type=int, default=200)
    ap.add_argument('--e2-cases', type=int, default=None, help='число исследований ACDC (тест) в Э2, по умолчанию все')
    ap.add_argument('--iso-cases', type=int, default=10)
    ap.add_argument('--n-tune', type=int, default=40)
    ap.add_argument('--mms-max', type=int, default=None)
    ap.add_argument('--seed', type=int, default=20261027)
    ap.add_argument('--no-lcc', action='store_true', help='не применять ограничение связности ЛЖ')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    skip = set(s.strip() for s in a.skip.split(',') if s.strip())
    t0 = time.time()
    log = open(os.path.join(a.out, 'log.txt'), 'w', encoding='utf-8')
    def say(*s):
        msg = ' '.join(str(x) for x in s)
        print(msg, flush=True); log.write(msg + '\n'); log.flush()
    errors = []

    acdc = dd.list_acdc(a.acdc) if os.path.isdir(a.acdc) else []
    mms = dd.list_mms(a.mms) if os.path.isdir(a.mms) else []
    tr = [c for c in acdc if c['split'] == 'train']; te = [c for c in acdc if c['split'] == 'test']
    say(f'ACDC: обучение {len(tr)}, тест {len(te)}; M&Ms размеченных: {len(mms)}')
    if not acdc:
        say(f'ACDC не найден в {a.acdc}'); sys.exit(1)
    if a.quick:
        tr, te, mms = even(tr, 6), even(te, 4), even(mms, 4)
        a.n_mc, a.n_mc_iso, a.iso_cases, a.n_tune = 40, 20, 1, 4
    if a.mms_max:
        mms = even(mms, a.mms_max)

    env = {'python': platform.python_version(), 'platform': platform.platform(), 'args': vars(a),
           'numpy': np.__version__}
    for m in ('scipy', 'nibabel', 'maxflow', 'matplotlib'):
        try:
            env[m] = __import__(m).__version__
        except Exception:
            env[m] = None
    json.dump(env, open(os.path.join(a.out, 'environment.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    summary = ['# Эксперимент статьи 6 (раздел 3.6, Г3.6.3а, Г3.6.3б)', '']

    # ---------------- Э1
    if 'e1' not in skip:
        say('Э1: эллипсоиды (лемма 3.10)')
        rows = ex.run_e1(n_rot=5 if a.quick else 20)
        write_csv(os.path.join(a.out, 'e1_phantoms.csv'), rows)
        summary += ['## Э1. Лемма 3.10: F/A на эллипсоидах', '',
                    '| Шаг решётки, мм | Ориентация | n | F/A: среднее | мин | макс | Отн. погрешность 2F/3: среднее | макс. по модулю |',
                    '|---|---|---|---|---|---|---|---|']
        for sp in sorted({r['spacing'] for r in rows}):
            for o in ('axes', 'random'):
                rs = [r for r in rows if r['spacing'] == sp and r['orient'] == o]
                v = np.array([r['F_over_A'] for r in rs]); e = np.array([r['A_est_rel_err'] for r in rs])
                summary.append(f"| {sp.replace('.', ',')} | {'по осям' if o == 'axes' else 'случайная'} | {len(rs)} | "
                               f"{fmt(v.mean())} | {fmt(v.min())} | {fmt(v.max())} | {fmt(e.mean())} | {fmt(np.abs(e).max())} |")
        summary += ['', 'Ожидание: 1 ≤ F/A ≤ 3; при равномерном распределении нормалей F/A → 1,5.', '']

    # ---------------- Э2
    if 'e2' not in skip:
        base = {'sigma_b': [1.0, 2.0], 'theta': [0.0, 0.25, 0.5, 0.75, 1.0], 'L': [2.0, 5.0, 10.0],
                'shifts': [-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0], 'seed': a.seed}
        cases = even(te, a.e2_cases)
        jobs = [(c, dict(base, iso=False, n_mc=a.n_mc)) for c in cases]
        jobs += [(c, dict(base, iso=True, n_mc=a.n_mc_iso)) for c in even(te, a.iso_cases)]
        say(f'Э2: Монте-Карло на эталонных масках, заданий {len(jobs)}')
        res = ex.pmap(ex.e2_case, jobs, a.workers)
        rows = [r for x in res if 'rows' in x for r in x['rows']]
        srows = [r for x in res if 'shift' in x for r in x['shift']]
        errors += [x['error'] for x in res if 'error' in x]
        write_csv(os.path.join(a.out, 'e2_mc.csv'), rows)
        write_csv(os.path.join(a.out, 'e2_shift.csv'), srows)
        summary += ['## Э2. Монте-Карло на эталонных масках ЛЖ (ACDC, тест)', '',
                    'Отношение эмпирического СКО ошибки к аналитическому, медиана по исследованиям '
                    '[межквартильный размах]: модель смещения границы (3.33)–(3.35) и модель независимых вокселей (3.27).', '']
        for grid in ('native', 'iso1'):
            g = [r for r in rows if r['grid'] == grid]
            if not g:
                continue
            summary += [f"### Решётка: {'исходная' if grid == 'native' else 'изотропная 1 мм'} (исследований {len({r['id'] for r in g})})", '',
                        '| σ_b, мм | θ_с | L_кор, мм | ФВ: смещение границы | ФВ: независимые воксели | КДО: смещение | КДО: незав. | r эмп. | r (3.33) | доля |R| ≤ (3.36) |',
                        '|---|---|---|---|---|---|---|---|---|---|']
            keys = sorted({(r['sigma_b'], r['theta_c'], r['L_kor']) for r in g})
            for k in keys:
                rs = [r for r in g if (r['sigma_b'], r['theta_c'], r['L_kor']) == k]
                q = lambda f: np.nanpercentile([r[f] for r in rs], [50, 25, 75])
                def cell(f):
                    m, lo, hi = q(f); return f'{fmt(m, 2)} [{fmt(lo, 2)}; {fmt(hi, 2)}]'
                summary.append(f"| {fmt(k[0], 1)} | {fmt(k[1], 2)} | {fmt(k[2], 0) if k[1] < 1 else '–'} | {cell('ratio_bnd_FV')} | "
                               f"{cell('ratio_ind_FV')} | {cell('ratio_bnd_KDO')} | {cell('ratio_ind_KDO')} | "
                               f"{fmt(np.nanmedian([r['r_emp'] for r in rs]), 2)} | {fmt(np.nanmedian([r['r_an'] for r in rs]), 2)} | "
                               f"{fmt(np.mean([r['R_within_bound'] for r in rs]), 3)} |")
            summary.append('')
        summary += ['### Равномерный сдвиг границы: ΔФВ, п. п. (медиана по исследованиям)', '',
                    '| Решётка | h, мм | ΔФВ точно | (3.37) | (3.38) | медиана |(3.37) − точно| |', '|---|---|---|---|---|---|']
        for grid in ('native', 'iso1'):
            for h in base['shifts']:
                rs = [r for r in srows if r['grid'] == grid and r['h_mm'] == h]
                if rs:
                    summary.append(f"| {grid} | {fmt(h, 1)} | {fmt(np.median([r['dFV_exact_pp'] for r in rs]), 2)} | "
                                   f"{fmt(np.median([r['dFV_337_pp'] for r in rs]), 2)} | {fmt(np.median([r['dFV_338_pp'] for r in rs]), 2)} | "
                                   f"{fmt(np.median([abs(r['dFV_337_pp'] - r['dFV_exact_pp']) for r in rs]), 2)} |")
        summary.append('')
        try:
            import figs6
            figs6.fig_3_4(rows, a.out); figs6.fig_3_5(srows, a.out)
        except Exception as e:  # noqa
            errors.append(f'рисунки Э2: {e}')

    # ---------------- Э3
    if 'e3' not in skip:
        u_thr = [0.1, 0.2, 0.3, 0.4]
        opt = {'seed': a.seed, 'u_thr': u_thr, 'max_pts': 3000, 'lcc': not a.no_lcc}
        say('Э3: признаки по обучающей части ACDC')
        smp = ex.pmap(ex.e3_samples, [(c, 3000, a.seed + i) for i, c in enumerate(tr)], a.workers)
        errors += [x['error'] for x in smp if 'error' in x]
        X = np.concatenate([x['X'] for x in smp if 'X' in x]); Y = np.concatenate([x['Y'] for x in smp if 'Y' in x])
        model = ex.fit_logistic(X, Y)
        say(f'  логистическая модель: потери {model["loss"]:.4f}, выборка {len(Y)}')
        lams = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
        tune = even(tr, a.n_tune)
        say(f'Э3: выбор λ на {len(tune)} пациентах обучающей части')
        tres = ex.pmap(ex.e3_case, [(c, model, lams, 'tune', opt) for c in tune], a.workers)
        errors += [x['error'] for x in tres if 'error' in x]
        dice = {l: np.mean([x[ph][l] for x in tres if 'error' not in x for ph in ex.PHASES]) for l in lams}
        lam = max(dice, key=dice.get)
        write_csv(os.path.join(a.out, 'e3_lambda.csv'), [{'lambda': l, 'dice_mean': d} for l, d in dice.items()])
        say(f'  λ = {lam} (средний Dice {dice[lam]:.4f})')
        say('Э3: разметка обучающей части и оценка параметров (3.41)')
        trr = ex.pmap(ex.e3_case, [(c, model, [lam], 'disp', opt) for c in tr], a.workers)
        errors += [x['error'] for x in trr if 'error' in x]
        trr = [x for x in trr if 'error' not in x]
        prm = ex.estimate_params(trr, seed=a.seed)
        say(f"  σ_υ = {math.sqrt(prm['sigma_u2']):.3f} мм, σ_с = {math.sqrt(prm['sigma_c2']):.3f} мм, "
            f"L_кор = {prm['L_kor']:.2f} мм, h̄ = {prm['h_mean']:.3f} мм")
        mdl = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in model.items()}
        json.dump({'model': mdl, 'lambda': lam, 'params': prm}, open(os.path.join(a.out, 'e3_params.json'), 'w'),
                  ensure_ascii=False, indent=1)
        write_csv(os.path.join(a.out, 'e3_corr.csv'),
                  [{'t_mm': t, 'corr': c, 'n_pairs': n} for t, c, n in zip(prm['corr_t'], prm['corr'], prm['corr_n'])])
        say(f'Э3: проверка – ACDC тест {len(te)}, M&Ms {len(mms)}')
        tst = ex.pmap(ex.e3_case, [(c, model, [lam], 'eval', opt) for c in te + mms], a.workers)
        errors += [x['error'] for x in tst if 'error' in x]
        rows = [ex.evaluate_case(x, prm, u_thr) for x in tst if 'error' not in x]
        rows_tr = [ex.evaluate_case(x, prm, u_thr) for x in trr]
        write_csv(os.path.join(a.out, 'e3_cases.csv'), rows)
        write_csv(os.path.join(a.out, 'e3_train_cases.csv'), rows_tr)
        bad = [r['id'] for r in rows if not r.get('label_check', True)]
        if bad:
            errors.append('проверка метки ЛЖ не пройдена: ' + ', '.join(bad[:20]))
        # диагностические рисунки: 8 худших по ошибке ФВ в ACDC и 4 в M&Ms, 2 лучших ACDC
        ok = [x for x in rows if not x.get('fail')]
        worst = sorted([x for x in ok if x['dataset'] == 'ACDC'], key=lambda x: -abs(x['e_FV_pp']))
        pick = worst[:8] + worst[-2:] + sorted([x for x in ok if x['dataset'] == 'M&Ms'], key=lambda x: -abs(x['e_FV_pp']))[:4]
        byid = {(c['dataset'], c['id']): c for c in te + mms}
        dj = [(byid[(x['dataset'], x['id'])], model, lam, opt, os.path.join(a.out, 'diag')) for x in pick
              if (x['dataset'], x['id']) in byid]
        errors += [e for e in ex.pmap(ex.e3_diag, dj, a.workers) if e]
        summ = ex.summarize_e3(rows, u_thr, seed=a.seed)
        json.dump(summ, open(os.path.join(a.out, 'e3_summary.json'), 'w'), ensure_ascii=False, indent=1, default=float)
        summary += ['## Э3. Фактические ошибки автоматической разметки ЛЖ', '',
                    f"Параметры по обучающей части ACDC ({prm['n_units']} фаз, {prm['n_pts']} точек поверхности): "
                    f"σ_υ = {fmt(math.sqrt(prm['sigma_u2']))} мм; σ_с = {fmt(math.sqrt(prm['sigma_c2']))} мм "
                    f"(по ковариации КД–КС: {fmt(math.sqrt(prm['sigma_c2_cov']) if np.isfinite(prm['sigma_c2_cov']) else float('nan'))} мм); "
                    f"L_кор = {fmt(prm['L_kor'], 2)} мм; h̄ = {fmt(prm['h_mean'])} мм; "
                    f"корреляция средних смещений КД и КС r = {fmt(prm['r_hbar_ED_ES'], 2)} (пар {prm['n_pairs']}); λ = {fmt(lam, 2)}.", '',
                    'Варианты: а – параметры (3.41) и формулы (3.33)–(3.35); б – σ_b по полю P (3.32); в – независимые воксели (3.27). '
                    'z = (ошибка − ожидаемое смещение)/σ; ожидается SD(z) ≈ 1 и покрытие |z| ≤ 1,96 около 0,95.', '',
                    '| Группа | n | Dice КД/КС | ошибка ФВ: среднее; СКО, п. п. | SD(z) ФВ: а | б | в | покрытие ФВ: а | б | в |',
                    '|---|---|---|---|---|---|---|---|---|---|']
        for s in summ:
            def sdc(v):
                k = f'z_{v}_FV_sd'
                return f"{fmt(s.get(k), 2)} [{fmt(s[k + '_ci'][0], 2)}; {fmt(s[k + '_ci'][1], 2)}]" if k in s else '–'
            def cvc(v):
                k = f'z_{v}_FV_cov'
                return f"{fmt(s.get(k), 2)} [{fmt(s[k + '_ci'][0], 2)}; {fmt(s[k + '_ci'][1], 2)}]" if k in s else '–'
            summary.append(f"| {s['group']} | {s['n']} | {fmt(s['dice_ED_med'])}/{fmt(s['dice_ES_med'])} | "
                           f"{fmt(s['e_FV_mean_pp'], 2)}; {fmt(s['e_FV_sd_pp'], 2)} | {sdc('a')} | {sdc('b')} | {sdc('c')} | "
                           f"{cvc('a')} | {cvc('b')} | {cvc('c')} |")
        summary += ['', f"### Раздельное систематическое смещение фаз: h̄_КД = {fmt(prm['h_mean_ED'])} мм, h̄_КС = {fmt(prm['h_mean_ES'])} мм", '',
                    '| Группа | n | ошибка ФВ: среднее; медиана, п. п. | ожидаемое смещение ФВ: общее h̄; раздельное, п. п. | SD(z) ФВ: а | б | покрытие ФВ: а | б |',
                    '|---|---|---|---|---|---|---|---|']
        for s in summ:
            def sdc(v, pre='zp'):
                k = f'{pre}_{v}_FV_sd'
                return f"{fmt(s.get(k), 2)} [{fmt(s[k + '_ci'][0], 2)}; {fmt(s[k + '_ci'][1], 2)}]" if k in s else '–'
            def cvc(v, pre='zp'):
                k = f'{pre}_{v}_FV_cov'
                return f"{fmt(s.get(k), 2)} [{fmt(s[k + '_ci'][0], 2)}; {fmt(s[k + '_ci'][1], 2)}]" if k in s else '–'
            summary.append(f"| {s['group']} | {s['n']} | {fmt(s['e_FV_mean_pp'], 2)}; {fmt(s['e_FV_med_pp'], 2)} | "
                           f"{fmt(s['bias_FV_mean_pp'], 2)}; {fmt(s['bias2_FV_mean_pp'], 2)} | {sdc('a')} | {sdc('b')} | {cvc('a')} | {cvc('b')} |")
        summary += ['', '### Покрытие интервалов (3.40) и медианная ширина интервала ФВ', '',
                    '| Группа | U_пор | КДО | КСО | ФВ | ширина ФВ, п. п. |', '|---|---|---|---|---|---|']
        for s in summ:
            for t in u_thr:
                summary.append(f"| {s['group']} | {fmt(t, 2)} | {fmt(s[f'int_KDO_{t}'], 2)} | {fmt(s[f'int_KSO_{t}'], 2)} | "
                               f"{fmt(s[f'int_FV_{t}'], 2)} | {fmt(s[f'int_wFV_{t}_med'], 1)} |")
        summary.append('')
        for ds in sorted({r['dataset'] for r in rows}):
            rr = [r for r in rows if r['dataset'] == ds]
            summary.append(f"{ds}: доля фаз, где минимальный разрез дал больше одной 26-компоненты ЛЖ (до ограничения связности): "
                           f"{fmt(np.mean([r['ncc_ED'] > 1 for r in rr] + [r['ncc_ES'] > 1 for r in rr]), 2)}")
        fails = [r['id'] for r in rows if r.get('fail')]
        summary.append(f'Отказы автоматической разметки (пустая маска): {len(fails)} {", ".join(fails[:20])}')
        try:
            import figs6
            figs6.fig_corr(prm, a.out)
        except Exception as e:  # noqa
            errors.append(f'рисунок корреляции: {e}')

    summary += ['', f'Время работы: {(time.time() - t0) / 60:.1f} мин.']
    open(os.path.join(a.out, 'summary.md'), 'w', encoding='utf-8').write('\n'.join(summary))
    if errors:
        open(os.path.join(a.out, 'errors.txt'), 'w', encoding='utf-8').write('\n'.join(errors))
        say(f'Ошибок: {len(errors)} – см. errors.txt')
    say(f'Готово: {a.out}/summary.md ({(time.time() - t0) / 60:.1f} мин)')


if __name__ == '__main__':
    main()
