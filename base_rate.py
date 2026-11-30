# Base-rate test for the pitfall audit (Arp et al., P7/P8: the test sets are balanced 50/50, while in a
# real network only a small share of the traffic is DDoS).
#
# Uses already trained models (FLAD/FedAvg run folders with *-global-model.keras, or baseline folders with
# baseline-model.joblib) and the clients' test sets; nothing is retrained. All test sets are pooled.
# For each attack share p in --rates it reports:
#   expected   precision and F1 computed from the model's measured TPR and FPR:
#              precision = TPR*p / (TPR*p + FPR*(1-p))
#   sampled    (only for rates with at least 10 attacks) all the benign test flows plus a random sample of
#              attack flows so that attacks are a share p of the set, repeated --repeats times (mean)
#   FalseAlarmsPerAttack   benign flows flagged as DDoS for every attack correctly detected
# Note: with N benign test flows, an FPR below 1/N cannot be measured (it shows as 0).
#
# Usage:
#   python base_rate.py -c csv_clients -r results/csv_dup results/csv_dup_pitfalls/baselines -o results/csv_dup_pitfalls/base_rate.csv

import argparse
import glob
import os
import sys

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from flad_evaluate import load_test_sets, THRESHOLD

tf.config.set_visible_devices([], 'GPU')


def predictions(run, clients_folder):
    # pooled (Y_true, Y_pred) over all the clients' test sets
    tests = load_test_sets(clients_folder, run)
    keras = glob.glob(os.path.join(run, "*-global-model.keras"))
    if keras:
        model = tf.keras.models.load_model(keras[0], compile=False)
        pred = {n: (np.squeeze(model.predict(X, batch_size=2048, verbose=0), axis=-1) > THRESHOLD).astype(int)
                for n, (X, _) in tests.items()}
    else:
        model = joblib.load(os.path.join(run, "baseline-model.joblib"))
        pred = {}
        for n, (X, _) in tests.items():
            m = model[n] if isinstance(model, dict) else model
            pred[n] = m.predict(X.reshape(X.shape[0], -1)).astype(int)
    return np.concatenate([tests[n][1] for n in tests]), np.concatenate([pred[n] for n in tests])


def f1(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0


def evaluate(Y, P, rates, repeats, rng):
    ben, att = np.where(Y == 0)[0], np.where(Y == 1)[0]
    tpr = P[att].mean()
    fpr = P[ben].mean()
    rows = []
    for p in rates:
        prec = tpr * p / (tpr * p + fpr * (1 - p)) if tpr * p + fpr * (1 - p) > 0 else 0.0
        row = {'AttackShare': p, 'TPR': tpr, 'FPR': fpr, 'ExpectedPrecision': prec, 'ExpectedF1': f1(prec, tpr),
               'FalseAlarmsPerAttack': fpr * (1 - p) / (tpr * p) if tpr > 0 else float('inf')}
        n_att = int(round(len(ben) * p / (1 - p)))
        if 10 <= n_att <= len(att):
            precs, f1s = [], []
            for _ in range(repeats):
                idx = np.concatenate([ben, rng.choice(att, n_att, replace=False)])
                tp = int(((Y[idx] == 1) & (P[idx] == 1)).sum())
                fp = int(((Y[idx] == 0) & (P[idx] == 1)).sum())
                pr = tp / (tp + fp) if tp + fp > 0 else 0.0
                precs.append(pr)
                f1s.append(f1(pr, tp / n_att))
            row.update({'SampledAttacks': n_att, 'SampledPrecision': np.mean(precs), 'SampledF1': np.mean(f1s)})
        rows.append(row)
    return rows


def main(argv):
    parser = argparse.ArgumentParser(description='Precision/F1 of trained models when attacks are rare (P7/P8)',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-c', '--clients', type=str, required=True)
    parser.add_argument('-r', '--runs', nargs='+', required=True, help='Folders containing run folders')
    parser.add_argument('-o', '--output', type=str, required=True, help='Output CSV file')
    parser.add_argument('--rates', nargs='+', type=float, default=[0.5, 0.1, 0.01, 0.001])
    parser.add_argument('--repeats', type=int, default=100)
    parser.add_argument('-S', '--seed', type=int, default=0)
    args = parser.parse_args(argv)
    rng = np.random.default_rng(args.seed)

    rows = []
    for root in args.runs:
        runs = sorted({os.path.dirname(m) for m in glob.glob(os.path.join(root, "*_seed*", "*-global-model.keras")) +
                       glob.glob(os.path.join(root, "*_seed*", "baseline-model.joblib"))})
        for run in runs:
            config, seed = os.path.basename(run).rsplit("_seed", 1)
            Y, P = predictions(run, args.clients)
            for r in evaluate(Y, P, args.rates, args.repeats, rng):
                rows.append(dict({'Config': config, 'Seed': int(seed)}, **r))
            print("done " + run, flush=True)

    table = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    table.to_csv(args.output, index=False)
    summary = table.drop(columns=['Seed']).groupby(['Config', 'AttackShare'], sort=False).mean()
    summary.to_csv(args.output.replace('.csv', '-summary.csv'))
    pd.set_option('display.width', 220)
    print(summary.round(4).to_string())
    print("Saved " + args.output + " and " + args.output.replace('.csv', '-summary.csv'))


if __name__ == "__main__":
    main(sys.argv[1:])
