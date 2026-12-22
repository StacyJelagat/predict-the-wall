"""Trains, tests, draws the charts and writes the results into the README."""
import pathlib, re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from data import load
from model import MODELS, score

ROOT = pathlib.Path(__file__).parent
RED, TEAL, INK, SOFT, GRID = '#d92d17', '#0a9187', '#17110f', '#665b57', '#e4dedb'
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': SOFT, 'xtick.color': SOFT, 'ytick.color': SOFT,
                     'axes.edgecolor': GRID, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True})


def fill(name, head, rows):
    text = '\n'.join('| ' + ' | '.join(map(str, r)) + ' |' for r in [head, ['---'] * len(head), *rows])
    page = ROOT / 'README.md'
    page.write_text(re.sub(rf'(<!-- {name} -->\n).*?(<!-- end -->)', lambda m: f'{m[1]}{text}\n{m[2]}', page.read_text(), flags=re.S))


def titled(title, note):
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160)
    fig.subplots_adjust(top=.8, bottom=.14, left=.1, right=.95)
    fig.text(.03, .94, title, size=13, weight='bold'); fig.text(.03, .88, note, size=9.5, color=SOFT)
    ax.tick_params(length=0); ax.grid(axis='y', color=GRID, lw=.8); ax.yaxis.set_major_formatter('{x:.0f}%')
    return fig, ax


def main():
    runners = load()
    results, chances = [], {}
    for year in (2015, 2016, 2017):
        train, test = runners[runners.year != year], runners[runners.year == year]
        for name, model in MODELS.items():
            chances[year, name] = model(train, test)
            results.append({'year': year, 'model': name, **score(test.crash.to_numpy(), chances[year, name])})
    r = pd.DataFrame(results)

    mean = r.groupby('model', sort=False)[['auc', 'brier', 'top']].mean()
    fill('models', ['model', 'ranks a crasher above a non-crasher', 'crashed among its riskiest 10%', 'Brier score (lower is better)'],
         [[n, f'{m.auc:.0%}', '' if np.isnan(m.top) else f'{m.top:.0%}', f'{m.brier:.3f}'] for n, m in mean.iterrows()])
    best = 'boosted trees, 6 numbers'
    fill('years', ['race it never saw', 'crashes it expected', 'crashes that happened'],
         [[x.year, f'{x.predicted:.0%}', f'{x.actual:.0%}'] for x in r[r.model == best].itertuples()])

    slower = 1 - runners.leg4
    bands = pd.cut(slower, [-1, 0, .03, .06, .09, .12, 1], labels=['no slower', '0 to 3%', '3 to 6%', '6 to 9%', '9 to 12%', 'over 12%'])
    rule = runners.groupby(bands, observed=True).crash.agg(['size', 'mean'])
    fill('rule', ['fourth 5 km against the first', 'runners', 'later crashed'], [[i, f'{x["size"]:,.0f}', f'{x["mean"]:.0%}'] for i, x in rule.iterrows()])

    test, train = runners[runners.year == 2017], runners[runners.year != 2017]
    new = ~test.person.isin(train.person)
    p = chances[2017, best]
    print(f'2017: {new.mean():.0%} of runners never seen before, ranked right {roc_auc_score(test.crash[new], p[new]):.0%}; seen before {roc_auc_score(test.crash[~new], p[~new]):.0%}')

    fig, ax = titled('The more you slow before 20 km, the likelier the crash', 'Share of runners who crashed after 20 km, by how much slower their fourth 5 km was than their first')
    ax.bar(range(len(rule)), 100 * rule['mean'], width=.5, color=RED)
    for i, v in enumerate(rule['mean']): ax.text(i, 100 * v + 1.5, f'{v:.0%}', ha='center')
    ax.set_xticks(range(len(rule)), rule.index); ax.set_yticks([]); ax.grid(False)
    fig.savefig(ROOT / 'rule.png')

    fig, ax = titled('Good at who, bad at how many', 'Runners in ten equal groups from safest to riskiest: what the model expected and what happened')
    for year, colour in ((2015, TEAL), (2017, RED)):
        t = runners[runners.year == year]
        g = pd.DataFrame({'p': chances[year, best], 'y': t.crash.to_numpy()}).groupby(pd.qcut(chances[year, best], 10, labels=False)).mean() * 100
        ax.plot(g.p, g.y, 'o-', color=colour, lw=2, ms=7, mec='white', mew=1.5, label=f'{year} race')
    ax.plot([0, 100], [0, 100], color=SOFT, lw=1.5, ls=(0, (6, 4))); ax.text(80, 74, 'exactly right', color=SOFT)
    ax.xaxis.set_major_formatter('{x:.0f}%'); ax.set_xlabel('expected to crash'); ax.set_ylabel('crashed'); ax.legend(frameon=False)
    fig.savefig(ROOT / 'expected.png')


if __name__ == '__main__':
    main()
