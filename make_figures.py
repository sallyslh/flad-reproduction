# Regenerates the figures of the reproduction and of the pitfall tests from the result files in results/.
#
#   figures/fig4_webddos_syn_f1_per_round.png   paper Fig. 4 equivalent: validation F1 of the global model per round
#                                                on WebDDoS and on Syn, FLAD vs FedAvg E=1 / E=5 (seed 0, with duplicates)
#   figures/p8_precision_vs_attack_share.png     P8: precision vs share of attacks in the traffic (log scale),
#                                                mean and std over the seeds, all features and without Destination Port/Inbound
#   figures/p4_before_after.png                  P4: test F1 and WebDDoS TPR with all features and without
#                                                Destination Port and Inbound, mean and std over the seeds
#
# Usage:  python make_figures.py

import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

R = 'results'
OUT = 'figures'

# categorical colours in a fixed order (validated palette), one per method, the same in every figure
STYLE = {
    'flad':       {'label': 'FLAD',          'color': '#257de0', 'marker': 'o', 'ls': '-'},
    'fedavg_e1':  {'label': 'FedAvg E=1',    'color': '#f47230', 'marker': 's', 'ls': '--'},
    'fedavg_e5':  {'label': 'FedAvg E=5',    'color': '#00b894', 'marker': '^', 'ls': '-.'},
    'central_rf': {'label': 'Random forest (central)',   'color': '#f2a600', 'marker': 'D', 'ls': ':'},
    'local_rf':   {'label': 'Random forest (per client)', 'color': '#ee7fac', 'marker': 'v', 'ls': ':'},
}
TEXT, GRID = '#191919', '#e3e3e3'

plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#999999', 'axes.labelcolor': TEXT, 'xtick.color': TEXT,
                     'ytick.color': TEXT, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'legend.frameon': False,
                     'savefig.dpi': 200, 'savefig.bbox': 'tight'})


def per_round_log(run):
    files = glob.glob(os.path.join(run, 'mlp-*.csv'))
    return pd.read_csv(files[0]) if files else None


def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, client in zip(axes, ['WebDDoS', 'Syn']):
        for config in ['flad', 'fedavg_e1', 'fedavg_e5']:
            log = per_round_log(os.path.join(R, 'csv_dup', config + '_seed0'))
            if log is None:
                continue
            col = [c for c in log.columns if c.endswith('-' + client + '(f1)')][0]
            s = STYLE[config]
            ax.plot(log['Round'], log[col], color=s['color'], ls=s['ls'], lw=2, label=s['label'])
        ax.set_title(client, color=TEXT)
        ax.set_xlabel('Round')
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel('Validation F1')
    axes[1].legend(loc='lower right')
    fig.suptitle('F1 per round on WebDDoS and Syn (seed 0, with duplicates)', color=TEXT, y=1.02)
    fig.savefig(os.path.join(OUT, 'fig4_webddos_syn_f1_per_round.png'))
    plt.close(fig)


def p8():
    panels = [('base_rate.csv', 'All 80 features'), ('base_rate_drop.csv', 'Without Destination Port and Inbound')]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (file, title) in zip(axes, panels):
        path = os.path.join(R, 'csv_dup_pitfalls', file)
        if not os.path.isfile(path):
            continue
        t = pd.read_csv(path)
        for config in ['flad', 'fedavg_e1', 'fedavg_e5', 'central_rf', 'local_rf']:
            g = t[t['Config'] == config].groupby('AttackShare')['ExpectedPrecision'].agg(['mean', 'std']).reset_index()
            if len(g) == 0:
                continue
            s = STYLE[config]
            ax.errorbar(g['AttackShare'], g['mean'], yerr=g['std'].fillna(0), color=s['color'], ls=s['ls'], lw=2,
                        marker=s['marker'], ms=6, capsize=3, label=s['label'])
        ax.set_xscale('log')
        ax.set_xticks([0.001, 0.01, 0.1, 0.5])
        ax.set_xticklabels(['0.1%', '1%', '10%', '50%'])
        ax.set_xlabel('Share of attacks in the traffic')
        ax.set_title(title, color=TEXT)
        ax.set_ylim(0, 1.03)
    axes[0].set_ylabel('Precision (mean ± std over seeds)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, fontsize=8.5, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle('P8: precision when attacks are rare (pooled test sets)', color=TEXT, y=1.02)
    fig.savefig(os.path.join(OUT, 'p8_precision_vs_attack_share.png'))
    plt.close(fig)


def p4():
    rows = []
    for tag, features in [('csv_dup', 'All features'), ('csv_dup_drop', 'Without port and Inbound')]:
        for path in glob.glob(os.path.join(R, tag, '*_seed*', 'test-results.csv')):
            config = os.path.basename(os.path.dirname(path)).rsplit('_seed', 1)[0]
            t = pd.read_csv(path)
            rows.append({'config': config, 'features': features,
                         'F1': t[t['Client'] == 'AVERAGE']['F1'].iloc[0],
                         'WebDDoS TPR': t[t['Client'].str.endswith('WebDDoS')]['Recall(TPR)'].iloc[0]})
    d = pd.DataFrame(rows)
    configs = ['flad', 'fedavg_e1', 'fedavg_e5']
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    width = 0.36
    for ax, metric in zip(axes, ['F1', 'WebDDoS TPR']):
        for j, (features, alpha, hatch) in enumerate([('All features', 1.0, None), ('Without port and Inbound', 0.45, '//')]):
            means, stds = [], []
            for c in configs:
                v = d[(d['config'] == c) & (d['features'] == features)][metric]
                means.append(v.mean())
                stds.append(v.std())
            xs = [i + (j - 0.5) * width for i in range(len(configs))]
            ax.bar(xs, means, width=width - 0.03, yerr=stds, capsize=3,
                   color=[STYLE[c]['color'] for c in configs], alpha=alpha, hatch=hatch,
                   edgecolor='white', linewidth=0.8, label=features)
            for x, m, sd in zip(xs, means, stds):
                ax.text(x, m + (0 if pd.isna(sd) else sd) + 0.025, '{:.2f}'.format(m), ha='center', fontsize=8, color=TEXT)
        ax.set_xticks(range(len(configs)))
        ax.set_xticklabels([STYLE[c]['label'] for c in configs])
        ax.set_title('Test ' + metric + ' (mean ± std over seeds)', color=TEXT)
        ax.set_ylim(0, 1.12)
    handles = [plt.Rectangle((0, 0), 1, 1, color='#888888', alpha=1.0),
               plt.Rectangle((0, 0), 1, 1, color='#888888', alpha=0.45, hatch='//')]
    fig.legend(handles, ['All features', 'Without Destination Port and Inbound'], loc='lower center', ncol=2,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle('P4: effect of removing Destination Port and Inbound (with duplicates)', color=TEXT, y=1.02)
    fig.savefig(os.path.join(OUT, 'p4_before_after.png'))
    plt.close(fig)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    fig4()
    p8()
    p4()
    print('Saved figures in ' + OUT + '/')
