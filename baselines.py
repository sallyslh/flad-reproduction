# Simple baselines for the pitfall audit (Arp et al., P6 "inappropriate baseline") and a shortcut
# check on the features (P4 "spurious correlations").
#
# Baselines, trained on the same training sets and features, normalised in the same way and scored on the
# same test sets as FLAD/FedAvg (test-results.csv has the same format as flad_evaluate.py):
#   central_lr   one logistic regression trained on the training sets of all the clients pooled together
#   central_rf   one random forest (100 trees) trained on the pooled training sets
#   local_rf     each client trains its own random forest on its own training set only (no sharing at all)
# The central models see all the data in one place, which federated learning avoids for privacy reasons:
# they show what accuracy is possible, not a privacy-equivalent alternative.
#
# --feature_check: for every feature on its own, the best single threshold ("feature > t means DDoS") is
# learned on the pooled training sets and scored on the pooled test sets; also the random forest's
# feature importances. Writes feature_check.csv.
#
# Usage:
#   python baselines.py -c csv_clients -o results/csv_dup_pitfalls/baselines
#   python baselines.py -c csv_clients -o results/csv_dup_pitfalls/baselines --feature_check
#   python baselines.py -c csv_clients -o results/csv_dup_pitfalls/baselines_drop -D "Destination Port,Protocol"

import argparse
import glob
import os
import sys
import time

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from util_functions import load_csv_clients
from flad_evaluate import load_test_sets, metrics

MODELS = ['central_lr', 'central_rf', 'local_rf']


def flat(X):
    # (samples, 1, features, 1) -> (samples, features)
    return X.reshape(X.shape[0], -1)


def load_data(clients_folder, run_folder, seed, drop_features):
    subfolders = sorted(glob.glob(os.path.join(clients_folder, "*", "")))
    clients, feature_names, mins, maxs = load_csv_clients(subfolders, seed, drop_features=drop_features)
    os.makedirs(run_folder, exist_ok=True)
    # same file as flad_main.py, so that flad_evaluate.load_test_sets prepares the test sets identically
    np.savez(os.path.join(run_folder, "csv-features-scaler.npz"),
             feature_names=np.array(feature_names), mins=mins, maxs=maxs)
    train = {os.path.basename(os.path.normpath(c[0])): (flat(c[1]), c[2]) for c in clients}
    tests = {name: (flat(X), Y) for name, (X, Y) in load_test_sets(clients_folder, run_folder).items()}
    return train, tests, feature_names


def make_model(kind, seed):
    if kind.endswith('_lr'):
        return LogisticRegression(max_iter=2000)
    return RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed)


def predict(model, name, X):
    # model is either one classifier for all the clients or a dict {client: classifier}
    m = model[name] if isinstance(model, dict) else model
    return m.predict(X).astype(int)


def run_baseline(kind, seed, clients_folder, out_root, drop_features):
    run = os.path.join(out_root, kind + "_seed" + str(seed))
    train, tests, _ = load_data(clients_folder, run, seed, drop_features)
    t0 = time.time()
    if kind.startswith('central'):
        X = np.concatenate([x for x, _ in train.values()])
        Y = np.concatenate([y for _, y in train.values()])
        model = make_model(kind, seed).fit(X, Y)
    else:
        model = {name: make_model(kind, seed).fit(x, y) for name, (x, y) in train.items()}
    train_time = time.time() - t0
    joblib.dump(model, os.path.join(run, "baseline-model.joblib"))

    rows, all_true, all_pred = [], [], []
    for name, (X, Y) in tests.items():
        Y_pred = predict(model, name, X)
        rows.append(dict({'Client': name}, **metrics(Y, Y_pred)))
        all_true.append(Y)
        all_pred.append(Y_pred)
    table = pd.DataFrame(rows)
    avg = {'Client': 'AVERAGE'}
    for col in ['F1', 'Precision', 'Recall(TPR)', 'FPR', 'Accuracy']:
        avg[col] = table[col].mean()
    pooled = dict({'Client': 'POOLED'}, **metrics(np.concatenate(all_true), np.concatenate(all_pred)))
    table = pd.concat([table, pd.DataFrame([avg, pooled])], ignore_index=True)
    table['TrainingTime(sec)'] = train_time
    table.to_csv(os.path.join(run, "test-results.csv"), index=False)
    print(kind + "_seed" + str(seed) + " | avg F1 " + '{:.4f}'.format(avg['F1']) + " | avg TPR " +
          '{:.4f}'.format(avg['Recall(TPR)']) + " | avg FPR " + '{:.4f}'.format(avg['FPR']) +
          " | train " + '{:.1f}'.format(train_time) + "s", flush=True)


def feature_check(clients_folder, out_root, seed, drop_features):
    train, tests, features = load_data(clients_folder, os.path.join(out_root, "feature_check"), seed, drop_features)
    X = np.concatenate([x for x, _ in train.values()])
    Y = np.concatenate([y for _, y in train.values()])
    X_test = np.concatenate([x for x, _ in tests.values()])
    Y_test = np.concatenate([y for _, y in tests.values()])
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed).fit(X, Y)
    rows = []
    for i, f in enumerate(features):
        # depth-1 tree = the best single threshold on this feature
        stump = DecisionTreeClassifier(max_depth=1, random_state=seed).fit(X[:, [i]], Y)
        m = metrics(Y_test, stump.predict(X_test[:, [i]]).astype(int))
        rows.append({'Feature': f, 'SingleFeatureF1': m['F1'], 'SingleFeatureAccuracy': m['Accuracy'],
                     'SingleFeatureTPR': m['Recall(TPR)'], 'SingleFeatureFPR': m['FPR'],
                     'RFImportance': rf.feature_importances_[i], 'DistinctValues': len(np.unique(X[:, i]))})
    table = pd.DataFrame(rows).sort_values('SingleFeatureF1', ascending=False)
    path = os.path.join(out_root, "feature_check.csv")
    table.to_csv(path, index=False)
    pd.set_option('display.width', 200)
    print(table.head(20).round(4).to_string(index=False))
    print("\nTop 10 by random forest importance:")
    print(table.sort_values('RFImportance', ascending=False).head(10)[['Feature', 'RFImportance']].round(4).to_string(index=False))
    print("Saved " + path)


def main(argv):
    parser = argparse.ArgumentParser(description='Simple baselines (P6) and single-feature shortcut check (P4)',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-c', '--clients', type=str, required=True)
    parser.add_argument('-o', '--output', type=str, required=True)
    parser.add_argument('--models', nargs='+', default=MODELS, choices=MODELS)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('-D', '--drop_features', type=str, default=None, help='Comma-separated features to leave out')
    parser.add_argument('--feature_check', action='store_true', help='Only run the single-feature check')
    args = parser.parse_args(argv)
    drop = args.drop_features.split(',') if args.drop_features else None
    os.makedirs(args.output, exist_ok=True)

    if args.feature_check:
        feature_check(args.clients, args.output, args.seeds[0], drop)
        return
    for seed in args.seeds:
        for kind in args.models:
            if kind.endswith('_lr') and seed != args.seeds[0]:
                continue  # logistic regression is deterministic: one run is enough
            run_baseline(kind, seed, args.clients, args.output, drop)


if __name__ == "__main__":
    main(sys.argv[1:])
