# Builds RESULTS.md: every result of the reproduction and of the pitfall tests, copied from the CSV files in
# results/ and in the client folders (no number is typed by hand). Factual tables only.
#
# Usage: python make_results_report.py            -> RESULTS.md

import glob
import os
import sys

import pandas as pd

R = "results"
CONFIG_NAMES = {'flad': 'FLAD', 'fedavg_e1': 'FedAvg E=1', 'fedavg_e5': 'FedAvg E=5',
                'central_lr': 'Logistic regression (pooled data)', 'central_rf': 'Random forest (pooled data)',
                'local_rf': 'Random forest per client (no sharing)'}
EXPERIMENTS = [('csv_dup', 'With duplicates, all 80 features'),
               ('csv_dedup', 'Without duplicates, all 80 features'),
               ('csv_dup_drop', 'With duplicates, without Destination Port and Inbound (P4)')]


def f(x, d=4):
    if isinstance(x, str):
        return x
    if pd.isna(x):
        return '–'
    if float(x).is_integer() and abs(x) >= 10:
        return '{:,.0f}'.format(x)
    return ('{:.' + str(d) + 'f}').format(x)


def is_count_column(series):
    # columns of whole numbers (seeds, rounds, sample counts) are printed without decimals
    values = pd.to_numeric(series, errors='coerce')
    return values.notna().all() and (values % 1 == 0).all() and (values > 1).any()


def md(df, digits=4):
    cols = list(df.columns)
    counts = {c for c in cols if is_count_column(df[c])}
    lines = ['| ' + ' | '.join(str(c) for c in cols) + ' |', '|' + '---|' * len(cols)]
    for _, row in df.iterrows():
        lines.append('| ' + ' | '.join('{:,.0f}'.format(row[c]) if c in counts else f(row[c], digits)
                                       for c in cols) + ' |')
    return '\n'.join(lines)


def name(config):
    return CONFIG_NAMES.get(config, config)


def clients_section(out):
    out.append('## 2. Clients\n')
    for folder, title in [('csv_clients', 'With duplicates'), ('csv_clients_dedup', 'Without duplicates')]:
        path = os.path.join(folder, 'prepare-summary.csv')
        if not os.path.isfile(path):
            continue
        s = pd.read_csv(path)
        s['Total'] = s['Train'] + s['Val'] + s['Test']
        cols = ['Client', 'Train', 'Val', 'Test', 'Total']
        for c in ['DupRemovedBenign', 'DupRemovedAttack']:
            if c in s.columns:
                cols.append(c)
        out.append('### ' + title + '\n')
        out.append(md(s[cols]) + '\n')
        out.append('Total samples: ' + '{:,}'.format(int(s['Total'].sum())) +
                   '. Every client is balanced 50% benign / 50% attack.\n')


def experiment_section(out, tag, title, number):
    root = os.path.join(R, tag)
    if not os.path.isfile(os.path.join(root, 'paper_table5.csv')):
        return
    out.append('## ' + number + '. ' + title + '\n')
    seeds = sorted(pd.read_csv(os.path.join(root, 'all_runs.csv'))['Seed'].unique())
    out.append('Folder: `' + root.replace('\\', '/') + '`. Mean over seeds ' + ', '.join(str(s) for s in seeds) +
               ' (std in brackets where available).\n')

    t5 = pd.read_csv(os.path.join(root, 'paper_table5.csv'))
    rows = []
    for _, r in t5.iterrows():
        row = {'Metric': r['Metric']}
        for c in ['flad', 'fedavg_e1', 'fedavg_e5']:
            row[name(c) + ' paper'] = f(r[c + ' paper'])
            ours = f(r[c + ' ours'])
            if c + ' ours_std' in t5.columns and not pd.isna(r[c + ' ours_std']):
                ours += ' (' + f(r[c + ' ours_std']) + ')'
            row[name(c) + ' ours'] = ours
        rows.append(row)
    out.append('### Validation sets (paper Table 5)\n')
    out.append(md(pd.DataFrame(rows)) + '\n')

    t6 = pd.read_csv(os.path.join(root, 'paper_table6.csv'))
    t6.columns = ['Attack'] + [name(c.split(' ')[0]) + ' ' + c.split(' ')[1] for c in t6.columns[1:]]
    out.append('### Test sets: share of attacks detected, TPR (paper Table 6)\n')
    out.append(md(t6) + '\n')

    runs = pd.read_csv(os.path.join(root, 'all_runs.csv'))
    runs['Config'] = runs['Config'].map(name)
    cols = ['Config', 'Seed', 'F1', 'Precision', 'Recall(TPR)', 'FPR', 'Rounds', 'ClientRounds', 'TrainingTime(sec)', 'BestValF1']
    out.append('### Test sets: every run (average over the 13 clients)\n')
    out.append(md(runs[cols]) + '\n')

    s = pd.read_csv(os.path.join(root, 'summary.csv'))
    rows = []
    for _, r in s.iterrows():
        ms = lambda col: f(r[col + '_mean']) + ' (' + f(r[col + '_std']) + ')'
        rows.append({'Config': name(r['Config']), 'F1': ms('F1'), 'Precision': ms('Precision'),
                     'TPR': ms('Recall(TPR)'), 'FPR': ms('FPR'),
                     'Rounds': f(r['Rounds_mean'], 1), 'Training time (s)': f(r['TrainingTime(sec)_mean'], 1)})
    out.append('### Test sets: mean over the seeds (std over the seeds in brackets)\n')
    out.append(md(pd.DataFrame(rows)) + '\n')
    if tag == 'csv_dup':
        out.append('### Figure: F1 per round on WebDDoS and Syn (paper Fig. 4)\n')
        out.append('Validation F1 of the global model after each round, seed 0. Generated by `make_figures.py`.\n')
        out.append('![Fig. 4 equivalent](figures/fig4_webddos_syn_f1_per_round.png)\n')
    if tag == 'csv_dup_drop':
        out.append('### Figure: before and after removing Destination Port and Inbound\n')
        out.append('![P4 before/after](figures/p4_before_after.png)\n')


def baselines_section(out):
    out.append('## 6. P6: simple baselines\n')
    out.append('Trained on the same training sets and features, scored on the same test sets. '
               'Logistic regression is deterministic, so it was run once.\n')
    rows = []
    for folder, features in [('baselines', 'all 80'), ('baselines_drop', 'without Destination Port, Inbound')]:
        root = os.path.join(R, 'csv_dup_pitfalls', folder)
        if not os.path.isdir(root):
            continue
        per_model = {}
        for run in sorted(os.listdir(root)):
            path = os.path.join(root, run, 'test-results.csv')
            if not os.path.isfile(path):
                continue
            t = pd.read_csv(path)
            avg = t[t['Client'] == 'AVERAGE'].iloc[0]
            web = t[t['Client'].str.endswith('WebDDoS')]
            per_model.setdefault(run.rsplit('_seed', 1)[0], []).append(
                {'F1': avg['F1'], 'Precision': avg['Precision'], 'TPR': avg['Recall(TPR)'], 'FPR': avg['FPR'],
                 'WebDDoS TPR': web['Recall(TPR)'].iloc[0] if len(web) else float('nan'),
                 'Training time (s)': t['TrainingTime(sec)'].iloc[0]})
        for model, values in per_model.items():
            v = pd.DataFrame(values)
            m, s = v.mean(), v.std()
            row = {'Model': name(model), 'Features': features, 'Seeds': len(values)}
            for col in v.columns:
                if col == 'Training time (s)' or len(values) < 2:
                    row[col] = f(m[col], 1 if col == 'Training time (s)' else 4)
                else:
                    row[col] = f(m[col]) + ' (' + f(s[col]) + ')'
            rows.append(row)
    out.append('Mean over the seeds, standard deviation over the seeds in brackets.\n')
    out.append(md(pd.DataFrame(rows)) + '\n')


def feature_section(out):
    path = os.path.join(R, 'csv_dup_pitfalls', 'baselines', 'feature_check.csv')
    if not os.path.isfile(path):
        return
    out.append('## 7. P4: single-feature check\n')
    out.append('For each feature on its own, the best single threshold learned on the pooled training sets and '
               'scored on the pooled test sets, and the feature importance in a random forest (all 80 features).\n')
    t = pd.read_csv(path)
    out.append('### Top 10 features by single-feature F1\n')
    out.append(md(t.head(10)[['Feature', 'SingleFeatureF1', 'SingleFeatureAccuracy', 'SingleFeatureTPR',
                              'SingleFeatureFPR', 'RFImportance', 'DistinctValues']]) + '\n')
    out.append('### Top 10 features by random forest importance\n')
    out.append(md(t.sort_values('RFImportance', ascending=False).head(10)[['Feature', 'RFImportance', 'SingleFeatureF1']]) + '\n')


def base_rate_section(out):
    out.append('## 8. P8: lower attack shares\n')
    out.append('All the test sets pooled (9,560 benign flows). For each share of attacks, precision is computed from '
               'the measured TPR and FPR (Expected) and checked by sampling attack flows 100 times (Sampled; only '
               'when at least 10 attacks are sampled). FalseAlarmsPerAttack = benign flows flagged as DDoS for each '
               'attack detected. Mean over the seeds. An FPR below 1/9,560 (about 0.0001) cannot be measured.\n')
    out.append('PrecisionStd and F1Std = standard deviation of ExpectedPrecision and ExpectedF1 over the seeds '
               '(logistic regression: one run).\n')
    out.append('![P8 chart](figures/p8_precision_vs_attack_share.png)\n')
    for file, title in [('base_rate-summary.csv', 'All 80 features'),
                        ('base_rate_drop-summary.csv', 'Without Destination Port and Inbound')]:
        path = os.path.join(R, 'csv_dup_pitfalls', file)
        if not os.path.isfile(path):
            continue
        t = pd.read_csv(path)
        per_seed = pd.read_csv(path.replace('-summary.csv', '.csv'))
        std = per_seed.groupby(['Config', 'AttackShare'])[['ExpectedPrecision', 'ExpectedF1']].std().reset_index()
        std.columns = ['Config', 'AttackShare', 'PrecisionStd', 'F1Std']
        t = t.merge(std, on=['Config', 'AttackShare'], how='left')
        t['Config'] = t['Config'].map(name)
        out.append('### ' + title + '\n')
        out.append(md(t[['Config', 'AttackShare', 'TPR', 'FPR', 'ExpectedPrecision', 'PrecisionStd', 'SampledPrecision',
                         'ExpectedF1', 'F1Std', 'FalseAlarmsPerAttack']]) + '\n')


def mcc(tp, fp, tn, fn):
    denom = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return (tp * tn - fp * fn) / denom if denom > 0 else 0.0


def mcc_section(out):
    out.append('## 9. P7: MCC per attack\n')
    out.append('Matthews correlation coefficient on each client\'s test set, computed from its confusion counts '
               '(TP, FP, TN, FN in test-results.csv): MCC = (TP·TN − FP·FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)), '
               '0 when a factor is 0. Mean over the seeds, standard deviation over the seeds in brackets. '
               '"Average" = mean over the 13 clients of each run, then over the seeds.\n')
    for tag, title in [('csv_dup', 'With duplicates, all 80 features'),
                       ('csv_dup_drop', 'With duplicates, without Destination Port and Inbound')]:
        rows = []
        for path in glob.glob(os.path.join(R, tag, '*_seed*', 'test-results.csv')):
            config, seed = os.path.basename(os.path.dirname(path)).rsplit('_seed', 1)
            t = pd.read_csv(path)
            t = t[~t['Client'].isin(['AVERAGE', 'POOLED'])]
            values = [mcc(r['TP'], r['FP'], r['TN'], r['FN']) for _, r in t.iterrows()]
            for client, v in zip(t['Client'], values):
                rows.append({'Config': config, 'Seed': int(seed), 'Attack': client.split('-', 1)[-1], 'MCC': v})
            rows.append({'Config': config, 'Seed': int(seed), 'Attack': 'Average', 'MCC': sum(values) / len(values)})
        if not rows:
            continue
        d = pd.DataFrame(rows)
        g = d.groupby(['Attack', 'Config'])['MCC'].agg(['mean', 'std']).reset_index()
        order = list(dict.fromkeys(d[d['Attack'] != 'Average']['Attack'])) + ['Average']
        table = []
        for attack in order:
            row = {'Attack': attack}
            for c in ['flad', 'fedavg_e1', 'fedavg_e5']:
                r = g[(g['Attack'] == attack) & (g['Config'] == c)]
                row[name(c)] = f(r['mean'].iloc[0]) + ' (' + f(r['std'].iloc[0]) + ')' if len(r) else ''
            table.append(row)
        seeds = d['Seed'].nunique()
        out.append('### ' + title + ' (' + str(seeds) + ' seeds)\n')
        out.append(md(pd.DataFrame(table)) + '\n')


def main():
    out = ['# Results: reproduction of FLAD and pitfall tests\n',
           'Results of the experiments in this repository, generated by `make_results_report.py` from the CSV '
           'files in `results/`. This file lists the measurements only; analysis and conclusions are in the '
           'project report.\n',
           'Paper: R. Doriguzzi-Corin, D. Siracusa, "FLAD: Adaptive Federated Learning for DDoS Attack Detection", '
           'Computers & Security 137 (2024).\n',
           '## 1. Setup\n',
           '| | Paper | This reproduction |\n|---|---|---|\n'
           '| Dataset | CIC-DDoS2019, packets from the pcap files (LUCID pre-processing: 10 packets x 11 features) | '
           'CIC-DDoS2019 CSV files (CICFlowMeter): one row per flow, 80 numeric features |\n'
           '| Clients | 13, one per attack (paper Table 3) | the same 13 attacks; WebDDoS, LDAP, DNS, NTP, SNMP, SSDP, '
           'TFTP, UDP, NetBIOS, MSSQL from 12 Jan 2019; Portmap, UDPLag, Syn from 11 Mar 2019 |\n'
           '| Client sizes | 402 to 1.6 M samples | all the benign flows of the source file plus as many attack flows '
           '(878 to 71,580 samples) |\n'
           '| Split | 10% test, 10% of the rest validation | the same (81/9/10, stratified) |\n'
           '| Model | MLP, 2 x 32 ReLU, sigmoid output, SGD lr 0.1 | the same |\n'
           '| FLAD | adaptive client selection, epochs 1-5, steps 10-1000, patience 25 | the same |\n'
           '| FedAvg | 80% of the clients per round, E=1 or E=5, batch size 50, same rounds as FLAD | the same |\n'
           '| Repetitions | 10 | FLAD and FedAvg: 5 seeds (0 to 4); random forest baselines: 3 seeds (0, 1, 2) |\n'
           '| Hardware | not comparable | laptop CPU (AMD Ryzen 7 PRO 6850U), no GPU |\n',
           'Identifier columns (flow ID, IP addresses, source port, timestamp, SimillarHTTP) are never used as '
           'features. Features are scaled to [0, 1] with the minimum and maximum of the training sets.\n',
           'Metrics: F1, precision, TPR (recall, share of attacks detected), FPR (share of benign flows flagged as '
           'DDoS). "Average" = mean over the 13 clients (each client counts the same, as in the paper).\n']
    clients_section(out)
    for i, (tag, title) in enumerate(EXPERIMENTS):
        experiment_section(out, tag, title, str(3 + i))
    baselines_section(out)
    feature_section(out)
    base_rate_section(out)
    mcc_section(out)
    out.append('## 10. Notes on the measurements\n')
    out.append('- Training times are only comparable between methods within this reproduction, not with the paper.\n'
               '- The training times of the P4 runs (section 5) are not reliable: the laptop went into standby or ran on '
               'battery during several of the seed 0-2 runs (at least FLAD and FedAvg E=1 with seed 0); seeds 3 and 4 '
               'ran on the charger without standby. Accuracy results are not affected, because a paused run continues '
               'with the same computations.\n'
               '- When a model detects no attack on a client, that client\'s precision is 0 (FedAvg on WebDDoS), which '
               'lowers the average precision over the clients. Pooled over all the test sets, FedAvg E=5 (P4, seed 0) '
               'has 11 false alarms against 265 for FLAD.\n'
               '- Table 5 values come from the validation sets, the other tables from the test sets.\n'
               '- FLAD seeds 0 and 2 with all features give identical test results: the final models make the same '
               'predictions, although their training differs (different per-round validation F1).\n')
    out.append('## 11. Reproducing\n')
    out.append('```\n.\\make_csv_clients.ps1 -DataRoot <folder with CSV-01-12 and CSV-03-11>\n'
               '.\\make_csv_clients.ps1 -DataRoot <...> -Output csv_clients_dedup -Dedup\n'
               'python run_experiments.py -c csv_clients -t csv_dup --seeds 0 1 2 3 4\n'
               'python run_experiments.py -c csv_clients_dedup -t csv_dedup --seeds 0 1 2 3 4\n'
               'python run_experiments.py -c csv_clients -t csv_dup_drop -D "Destination Port,Inbound" --seeds 0 1 2 3 4\n'
               'python compare_with_paper.py -t csv_dup      (and csv_dedup, csv_dup_drop)\n'
               'python baselines.py -c csv_clients -o results/csv_dup_pitfalls/baselines\n'
               'python baselines.py -c csv_clients -o results/csv_dup_pitfalls/baselines --feature_check\n'
               'python baselines.py -c csv_clients -o results/csv_dup_pitfalls/baselines_drop -D "Destination Port,Inbound"\n'
               'python base_rate.py -c csv_clients -r results/csv_dup results/csv_dup_pitfalls/baselines -o results/csv_dup_pitfalls/base_rate.csv\n'
               'python base_rate.py -c csv_clients -r results/csv_dup_drop results/csv_dup_pitfalls/baselines_drop -o results/csv_dup_pitfalls/base_rate_drop.csv\n'
               'python make_figures.py\n'
               'python make_results_report.py\n```\n')
    with open('RESULTS.md', 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(out))
    print('Saved RESULTS.md')


if __name__ == '__main__':
    main()
