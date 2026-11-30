# Puts our results next to the values reported in the paper:
#   Table 5 (13 clients, average over 10 experiments): rounds, round time, total time, average F1 and its
#           std over the clients' validation sets, validation F1 on WebDDoS and Syn
#   Table 6 (TPR on each client's test set, average over the 10 experiments)
# Our values are the mean over our seeds (results/<tag>/<config>_seed<S>/).
#
# Usage: python compare_with_paper.py -t csv_dup        -> results/csv_dup/paper_table5.csv, paper_table6.csv

import argparse
import glob
import os
import sys

import pandas as pd

CONFIGS = ['flad', 'fedavg_e1', 'fedavg_e5']

# Doriguzzi-Corin & Siracusa, Computers & Security 137 (2024), Table 5
PAPER_TABLE5 = {
    'FL Rounds':        {'flad': 68,     'fedavg_e1': 68,     'fedavg_e5': 68},
    'Round Time (sec)': {'flad': 9.08,   'fedavg_e1': 34.19,  'fedavg_e5': 179.48},
    'Total Time (sec)': {'flad': 617,    'fedavg_e1': 2325,   'fedavg_e5': 12205},
    'F1 Score':         {'flad': 0.9667, 'fedavg_e1': 0.8577, 'fedavg_e5': 0.9157},
    'F1 StdDev':        {'flad': 0.0369, 'fedavg_e1': 0.2714, 'fedavg_e5': 0.1597},
    'F1 WebDDoS':       {'flad': 0.8990, 'fedavg_e1': 0.0815, 'fedavg_e5': 0.8148},
    'F1 Syn':           {'flad': 0.9877, 'fedavg_e1': 0.4563, 'fedavg_e5': 0.4613},
}

# Same paper, Table 6 (TPR on the clients' test sets)
PAPER_TABLE6 = {
    'WebDDoS': (0.7864, 0.0727, 0.7182), 'LDAP': (0.9306, 0.8972, 0.9306), 'Portmap': (0.9250, 0.8548, 0.9221),
    'DNS': (0.9779, 0.9060, 0.8799), 'UDPLag': (0.9652, 0.9978, 0.9984), 'NTP': (0.9660, 0.9874, 0.9701),
    'SNMP': (0.9574, 0.9211, 0.9586), 'SSDP': (0.9663, 0.9983, 0.9988), 'Syn': (0.9767, 0.3188, 0.3254),
    'TFTP': (0.9439, 0.9483, 0.9372), 'UDP': (0.9656, 0.9996, 0.9995), 'NetBIOS': (0.9218, 0.8581, 0.9272),
    'MSSQL': (0.9981, 0.9994, 0.9176), 'Average': (0.9699, 0.9396, 0.9155),
}


def client_short_name(folder_name):
    # "08-Syn" -> "Syn"
    return folder_name.split('-', 1)[1] if '-' in folder_name else folder_name


def our_table5(out_root):
    rows = {}
    for config in CONFIGS:
        runs = sorted(glob.glob(os.path.join(out_root, config + "_seed*", "federated-tuning.csv")))
        runs = [r for r in runs if glob.glob(os.path.join(os.path.dirname(r), "*-global-model.keras"))]
        if len(runs) == 0:
            continue
        values = []
        for path in runs:
            log = pd.read_csv(path)
            last = log.iloc[-1]
            web = [c for c in log.columns if c.endswith('WebDDoS(f1)')]
            syn = [c for c in log.columns if c.endswith('-Syn(f1)')]
            values.append({'FL Rounds': last['Round'],
                           'Round Time (sec)': log['Time(sec)'].mean(),
                           'Total Time (sec)': log['Time(sec)'].sum(),
                           'F1 Score': last['F1'], 'F1 StdDev': last['F1_std'],
                           'F1 WebDDoS': last[web[0]] if web else float('nan'),
                           'F1 Syn': last[syn[0]] if syn else float('nan')})
        df = pd.DataFrame(values)
        rows[config] = (df.mean(), df.std(), len(df))
    return rows


def our_table6(out_root):
    result = {}
    for config in CONFIGS:
        tables = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(out_root, config + "_seed*", "test-results.csv")))]
        if len(tables) == 0:
            continue
        per_client = pd.concat([t[~t['Client'].isin(['AVERAGE', 'POOLED'])] for t in tables])
        per_client['Client'] = per_client['Client'].map(client_short_name)
        tpr = per_client.groupby('Client')['Recall(TPR)'].mean()
        tpr['Average'] = pd.concat([t[t['Client'] == 'AVERAGE'] for t in tables])['Recall(TPR)'].mean()
        result[config] = (tpr, len(tables))
    return result


def main(argv):
    parser = argparse.ArgumentParser(description='Compares our results with the paper (Tables 5 and 6)')
    parser.add_argument('-t', '--tag', type=str, required=True, help='Experiment tag (results/<tag>)')
    args = parser.parse_args(argv)
    out_root = os.path.join("results", args.tag)

    t5 = our_table5(out_root)
    rows = []
    for metric, paper in PAPER_TABLE5.items():
        row = {'Metric': metric}
        for config in CONFIGS:
            row[config + ' paper'] = paper[config]
            if config in t5:
                mean, std, n = t5[config]
                row[config + ' ours'] = round(mean[metric], 4)
                row[config + ' ours_std'] = round(std[metric], 4) if n > 1 else None
        rows.append(row)
    table5 = pd.DataFrame(rows)
    table5.to_csv(os.path.join(out_root, "paper_table5.csv"), index=False)

    t6 = our_table6(out_root)
    rows = []
    for client, paper in PAPER_TABLE6.items():
        row = {'Attack': client}
        for i, config in enumerate(CONFIGS):
            row[config + ' paper'] = paper[i]
            if config in t6:
                row[config + ' ours'] = round(t6[config][0].get(client, float('nan')), 4)
        rows.append(row)
    table6 = pd.DataFrame(rows)
    table6.to_csv(os.path.join(out_root, "paper_table6.csv"), index=False)

    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print("Seeds per configuration: " + ", ".join(c + "=" + str(t5[c][2]) for c in t5))
    print("\nTable 5 (validation sets):\n" + table5.to_string(index=False))
    print("\nTable 6 (TPR on test sets):\n" + table6.to_string(index=False))
    print("\nSaved " + os.path.join(out_root, "paper_table5.csv") + " and paper_table6.csv")


if __name__ == "__main__":
    main(sys.argv[1:])
