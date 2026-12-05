import argparse
import json
import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
T95 = 4.302652729911275
CIF = ['cifar10_a0.1', 'cifar10_a0.5', 'cifar100_a0.1', 'cifar100_a0.5']
TIN = ['tiny_imagenet_a0.1', 'tiny_imagenet_a0.5']
SETTINGS = CIF + ['femnist', 'shakespeare'] + TIN
COL = {'cifar10_a0.1': 'CIFAR-10 a=0.1', 'cifar10_a0.5': 'CIFAR-10 a=0.5', 'cifar100_a0.1': 'CIFAR-100 a=0.1',
       'cifar100_a0.5': 'CIFAR-100 a=0.5', 'femnist': 'FEMNIST', 'shakespeare': 'Shakespeare',
       'tiny_imagenet_a0.1': 'Tiny-ImageNet a=0.1', 'tiny_imagenet_a0.5': 'Tiny-ImageNet a=0.5'}
BASE = ['heterofl', 'fjord', 'depthfl', 'inclusivefl', 'reefl', 'scalefl', 'darkdistill']
NAME = {'heterofl': 'HeteroFL', 'fjord': 'FjORD', 'depthfl': 'DepthFL', 'inclusivefl': 'InclusiveFL', 'reefl': 'ReeFL',
        'scalefl': 'ScaleFL', 'darkdistill': 'DarkDistill', 'lite': 'Lite-SNOWFL', 'snowfl': 'SNOWFL',
        'scalefl_tuned': 'ScaleFL (tuned)'}
REF = 'snowfl_T20_g0.5'
LITE = 'snowfl_T20_g0.99'
GRID = [REF, 'snowfl_T5_g0.5', LITE, 'snowfl_T5_g0.99']
GRID_ROWS = [('a', REF, 'T_reg=20, gamma=0.5'), ('b', LITE, 'T_reg=20, gamma=0.99 (Lite)'),
             ('c', 'snowfl_T5_g0.5', 'T_reg=5, gamma=0.5'), ('d', 'snowfl_T5_g0.99', 'T_reg=5, gamma=0.99')]
SCALE_ROWS = [('e', 'scalefl', 'beta=0.05, tau=3 (published)'), ('f', 'scalefl_b0.1_t3', 'beta=0.1, tau=3'),
              ('g', 'scalefl_b0.05_t1', 'beta=0.05, tau=1'), ('h', 'scalefl_b0.1_t1', 'beta=0.1, tau=1')]
SCALE_GRID = [r for _, r, _ in SCALE_ROWS]
LETTER = {r: l for l, r, _ in GRID_ROWS + SCALE_ROWS}
ABLATION = [(REF, 'Full SNOWFL, reassignment by scores (reference)'),
            ('ablation_device_limits', 'reassignment only within the tiers a device can host'),
            ('ablation_fixed_tiers', 'fixed tiers'),
            ('ablation_no_floor', 'w/o two-client floor'),
            ('ablation_no_perexit_ranking', 'w/o per-exit SNIP ranking'),
            ('ablation_uniform_masks', 'w/o SNIP (uniform masks of ScaleFL)'),
            ('ablation_no_score_smoothing', 'w/o score smoothing (mu=0)')]
SENSITIVITY = [('Permutation budget M', [('M=24', 'sensitivity_M24'), ('M=32', LITE), ('M=64', 'sensitivity_M64'),
                                         ('M=128', 'sensitivity_M128'), ('M=256', 'sensitivity_M256')]),
               ('Reassignment period T_reg', [('T_reg=1', 'sensitivity_T1'), ('T_reg=5', 'snowfl_T5_g0.99'),
                                              ('T_reg=10', 'sensitivity_T10'), ('T_reg=20', LITE),
                                              ('T_reg=40', 'sensitivity_T40')]),
               ('Public images scored by SNIP', [('16', 'sensitivity_snip16'), ('64', 'sensitivity_snip64'),
                                                 ('256', 'sensitivity_snip256'), ('640', 'sensitivity_snip640'),
                                                 ('1280', 'sensitivity_snip1280'), ('2500 (full)', LITE)]),
               ('Number of tiers G', [('G=3', 'sensitivity_G3'), ('G=4 (default)', LITE), ('G=5', 'sensitivity_G5')]),
               ('Diversity/alignment weight gamma', [('gamma=0.0', 'sensitivity_g0'), ('gamma=0.5', REF),
                                                     ('gamma=0.99', LITE)])]
MIXES = [('uniform 25/25/25/25', (0.25, 0.25, 0.25, 0.25), REF),
         ('more weak 40/30/20/10', (0.4, 0.3, 0.2, 0.1), 'mix_more_weak'),
         ('more strong 10/20/30/40', (0.1, 0.2, 0.3, 0.4), 'mix_more_strong')]


def series(path):
    data = pickle.load(open(path, 'rb'))
    best = None
    for tier in (data.get('multi_tier', {}) or {}).values():
        for run in tier.values():
            if isinstance(run, dict) and run.get('round') and (best is None or len(run['round']) > len(best['round'])):
                best = run
    if best is None:
        return None
    rounds = best.get('_rounds', {}) if isinstance(best.get('_rounds'), dict) else {}

    def keyed(name):
        values = best.get(name) or []
        listed = rounds.get(name + '::r')
        if not listed or len(listed) != len(values):
            listed = list(best['round'])[:len(values)]
        return {int(r): float(v) for r, v in zip(listed, values) if r is not None}

    exits = [e for e in range(8) if best.get(f'centralized_test_exit{e}_acc')]
    out = {'exits': exits}
    for e in exits:
        out[f'test{e}'] = keyed(f'centralized_test_exit{e}_acc')
        out[f'val{e}'] = keyed(f'centralized_val_exit{e}_acc')
    for part in ('test', 'val'):
        per = [out[f'{part}{e}'] for e in exits]
        common = set.intersection(*[set(p) for p in per]) if per and all(per) else set()
        out[part] = {r: float(np.mean([p[r] for p in per])) for r in sorted(common)}
    return out


def criteria(s, step=10):
    test = {r: v for r, v in s['test'].items() if r % step == 0}
    val = {r: v for r, v in s['val'].items() if r % step == 0}
    rounds = sorted(r for r in test if r in val)
    best_val = max(val[r] for r in rounds)
    selected = max(r for r in rounds if val[r] == best_val)
    last = sorted(test)[-3:]
    out = dict(valsel=test[selected], valmax=best_val, final=float(np.mean([test[r] for r in last])),
               finalval=float(np.mean([val[r] for r in sorted(val)[-3:]])))
    for i, e in enumerate(s['exits']):
        per = s[f'test{e}']
        out[f'e{i}_valsel'] = per.get(selected, float('nan'))
        out[f'e{i}_final'] = float(np.mean([per[r] for r in last]))
    return out


class Results:
    def __init__(self, results_dir, runs_file):
        spec = json.load(open(runs_file))
        self.seeds = tuple(spec['seeds'])
        self.data = {}
        self.missing = []
        self.unfinished = []
        for entry in spec['runs']:
            if entry.get('tables') is False:
                continue
            last_round = int(entry['env'].get('SNOWFL_NUM_ROUNDS', 200))
            for seed in self.seeds:
                rel = entry['output'].replace('{seed}', str(seed))
                path = os.path.join(results_dir, rel)
                if not os.path.exists(path):
                    self.missing.append(rel)
                    continue
                s = series(path)
                if not s or last_round not in s['test'] or last_round not in s['val']:
                    self.unfinished.append(rel)
                    continue
                self.data[(entry['setting'], entry['run'], seed)] = criteria(s)

    def run(self, setting, run, key):
        return {s: self.data[(setting, run, s)][key] for s in self.seeds if (setting, run, s) in self.data}

    def grid(self, setting):
        return GRID if setting in CIF + TIN else ['snowfl']

    def chosen(self, setting, seed, runs, key):
        if not all((setting, r, seed) in self.data for r in runs):
            return None
        return max(runs, key=lambda r: self.data[(setting, r, seed)][key])

    def method(self, setting, method, key):
        which = 'finalval' if key.endswith('final') else 'valmax'
        out = {}
        for seed in self.seeds:
            if method == 'snowfl':
                run = self.chosen(setting, seed, self.grid(setting), which)
            elif method == 'lite':
                run = LITE if setting in CIF + TIN else 'snowfl'
            elif method == 'scalefl_tuned':
                run = self.chosen(setting, seed, SCALE_GRID, which)
            else:
                run = method
            if run and (setting, run, seed) in self.data:
                out[seed] = self.data[(setting, run, seed)][key]
        return out

    def stats(self, values):
        v = [values[s] for s in self.seeds if s in values]
        if len(v) < len(self.seeds):
            return None
        return float(np.mean(v)), float(np.std(v, ddof=1))

    def paired(self, a, b):
        if any(s not in a or s not in b for s in self.seeds):
            return None
        d = np.array([a[s] - b[s] for s in self.seeds])
        return float(d.mean()), float(T95 * d.std(ddof=1) / np.sqrt(len(d))), int((d > 0).sum())

    def strongest(self, setting, key):
        best = None
        for m in BASE + (['scalefl_tuned'] if setting in CIF else []):
            st = self.stats(self.method(setting, m, key))
            if st and (best is None or st[0] > best[1]):
                best = (m, st[0])
        return best[0] if best else None


def mean_sd(st):
    return '--' if st is None else f'{st[0]:.2f} +- {st[1]:.2f}'


def build(res):
    tables = []
    methods = BASE + ['lite', 'snowfl']
    for key, title in (('valsel', 'Validation-selected average exit accuracy (%), mean +- SD over three seeds'),
                       ('final', 'Final-round average exit accuracy (%), mean of the last three evaluations, '
                                 'mean +- SD over three seeds')):
        rows = [[NAME[m]] + [mean_sd(res.stats(res.method(st, m, key))) for st in SETTINGS] for m in methods]
        tables.append((title, ['Method'] + [COL[st] for st in SETTINGS], rows))

    rows = []
    for st in SETTINGS:
        names, cells = [], []
        for key in ('valsel', 'final'):
            b = res.strongest(st, key)
            p = res.paired(res.method(st, 'snowfl', key), res.method(st, b, key)) if b else None
            names.append(NAME[b] if b else '--')
            cells.append('--' if p is None else f'{p[0]:+.2f} +- {p[1]:.2f}, {p[2]}/{len(res.seeds)}')
        name = names[0] if names[0] == names[1] else f'{names[0]} / {names[1]}'
        rows.append([COL[st], name] + cells)
    tables.append(('SNOWFL minus the strongest baseline, paired by seed: mean difference +- half-width of the 95 % '
                   'interval (t, n=3), seeds on which SNOWFL leads',
                   ['Setting', 'Strongest baseline', 'Validation-selected', 'Final-round'], rows))

    for key, title in (('valsel', 'Mechanism isolation on CIFAR, validation-selected accuracy (%)'),
                       ('final', 'Mechanism isolation on CIFAR, final-round accuracy (%)')):
        rows = []
        for run, label in ABLATION:
            row = [label]
            for st in CIF:
                values = res.run(st, run, key)
                cell = mean_sd(res.stats(values))
                if run != REF:
                    p = res.paired(values, res.run(st, REF, key))
                    if p:
                        cell += f' ({p[0]:+.2f}{"*" if abs(p[0]) > p[1] else ""})'
                row.append(cell)
            rows.append(row)
        rows.append(['ScaleFL, published setting (reference)'] + [mean_sd(res.stats(res.method(st, 'scalefl', key))) for st in CIF])
        tables.append((title + ', paired change against the first row in brackets, * = 95 % interval excludes zero',
                       ['Configuration'] + [COL[st] for st in CIF], rows))

    for key, title in (('valsel', 'validation-selected'), ('final', 'final-round')):
        rows = []
        for m in methods:
            row = [NAME[m]]
            for st in SETTINGS:
                per = [res.stats(res.method(st, m, f'e{e}_{key}')) for e in range(4)]
                row.append('--' if any(p is None for p in per) else '/'.join(f'{p[0]:.1f}' for p in per))
            rows.append(row)
        tables.append((f'Accuracy of exits 1/2/3/4 (%), {title}, mean over three seeds',
                       ['Method'] + [COL[st] for st in SETTINGS], rows))

    for title, entries in SENSITIVITY:
        rows = [[label] + [mean_sd(res.stats(res.run(st, run, 'final'))) for st in ('cifar10_a0.1', 'cifar100_a0.1')]
                for label, run in entries]
        tables.append((f'Sensitivity, final-round accuracy (%): {title}', ['Value', COL['cifar10_a0.1'], COL['cifar100_a0.1']], rows))

    rows = []
    for letter, run, label in GRID_ROWS:
        rows.append([f'({letter}) SNOWFL {label}'] + [mean_sd(res.stats(res.run(st, run if st in CIF + TIN else 'snowfl', 'valsel')))
                                                      for st in SETTINGS])
    row = ['SNOWFL, selected point, per seed']
    for st in SETTINGS:
        if st not in CIF + TIN:
            row.append('one configuration')
            continue
        picks = [res.chosen(st, s, GRID, 'valmax') for s in res.seeds]
        row.append('--' if None in picks else ' / '.join(LETTER[p] for p in picks))
    rows.append(row)
    rows.append(['SNOWFL, tuned'] + [mean_sd(res.stats(res.method(st, 'snowfl', 'valsel'))) for st in SETTINGS])
    tables.append(('Hyperparameter selection for SNOWFL on validation, validation-selected accuracy (%)',
                   ['Configuration'] + [COL[st] for st in SETTINGS], rows))

    rows = [[f'({letter}) {label}'] + [mean_sd(res.stats(res.run(st, run, 'valsel'))) for st in CIF] for letter, run, label in SCALE_ROWS]
    row = ['ScaleFL, selected point, per seed']
    for st in CIF:
        picks = [res.chosen(st, s, SCALE_GRID, 'valmax') for s in res.seeds]
        row.append('--' if None in picks else ' / '.join(LETTER[p] for p in picks))
    rows.append(row)
    rows.append(['ScaleFL, tuned'] + [mean_sd(res.stats(res.method(st, 'scalefl_tuned', 'valsel'))) for st in CIF])
    rows.append(['ScaleFL, tuned, final-round'] + [mean_sd(res.stats(res.method(st, 'scalefl_tuned', 'final'))) for st in CIF])
    tables.append(('Hyperparameter selection for ScaleFL on validation, validation-selected accuracy (%)',
                   ['Configuration'] + [COL[st] for st in CIF], rows))

    def weighted(values):
        v = [values[s] for s in res.seeds if s in values]
        return '--' if len(v) < len(res.seeds) else f'{float(np.mean(v)) + 1e-9:.2f}'

    def mix_of(st, pick, pi):
        out = {}
        for s in res.seeds:
            run = pick(s)
            if run and (st, run, s) in res.data:
                out[s] = sum(pi[e] * res.data[(st, run, s)][f'e{e}_valsel'] for e in range(4))
        return out

    head = ['Method'] + [f'{COL[st]}, {name}' for name, _, _ in MIXES for st in CIF]
    rows = [[NAME[m]] + [weighted(mix_of(st, lambda s, m=m: m, pi)) for _, pi, _ in MIXES for st in CIF] for m in BASE]
    rows.append(['SNOWFL, uniform-mix runs'] + [weighted(mix_of(st, lambda s, st=st: res.chosen(st, s, GRID, 'valmax'), pi))
                                               for _, pi, _ in MIXES for st in CIF])
    rows.append(['SNOWFL, runs trained under the mix'] + [weighted(mix_of(st, lambda s, run=run: run, pi)) for _, pi, run in MIXES for st in CIF])
    rows.append(['SNOWFL, average exit accuracy'] + [weighted(res.run(st, run, 'valsel')) for _, _, run in MIXES for st in CIF])
    tables.append(('Device mixes on CIFAR, validation-selected: deployment-weighted accuracy (%), and the average exit '
                   'accuracy of the runs trained under each mix', head, rows))
    return tables


def main():
    parser = argparse.ArgumentParser(description='Print the tables of the paper from the result files of the reported runs.')
    parser.add_argument('--results', default=ROOT, help='folder that holds results_snowfl/ and results_vit/ (default: repository root)')
    parser.add_argument('--runs', default=os.path.join(ROOT, 'cluster', 'reported_runs.json'), help='list of the reported runs')
    args = parser.parse_args()
    res = Results(args.results, args.runs)
    total = len(res.data) + len(res.missing) + len(res.unfinished)
    print(f'result files: {len(res.data)} of {total} found and complete')
    for rel in res.unfinished:
        print(f'not finished: {rel}')
    if res.missing:
        print(f'missing: {len(res.missing)} files, cells that need them show --')
    for title, head, rows in build(res):
        print(f'\n### {title}\n')
        print('| ' + ' | '.join(head) + ' |')
        print('|' + '---|' * len(head))
        for row in rows:
            print('| ' + ' | '.join(row) + ' |')


if __name__ == '__main__':
    main()
