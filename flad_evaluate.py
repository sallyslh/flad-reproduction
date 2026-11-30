# Final exam: scores trained global models on the clients' TEST sets, which are never used during
# federated training (training uses the training sets, the validation sets select clients and the
# best model).
#
# For every run folder (a folder with a *-global-model.keras file, as saved by flad_main.py) it writes
# <run>/test-results.csv with, for each client and on average:
#   F1, precision, recall (= TPR, share of attacks detected), FPR (share of benign flows flagged as DDoS),
#   accuracy, number of benign and attack test samples,
# plus the number of rounds and the training time taken from <run>/federated-tuning.csv.
#
# Usage:
#   python flad_evaluate.py -c csv_clients -r results/csv_dup        (every run folder under results/csv_dup)
#   python flad_evaluate.py -c sample_clients -r log/federated_training-20261129-101010

import argparse
import glob
import os
import sys

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix

from util_functions import load_set, load_csv_file, normalize_csv_features, has_csv_files

tf.config.set_visible_devices([], 'GPU')
THRESHOLD = 0.5  # same decision threshold as during training


def load_test_sets(clients_folder, run_folder, label_column=None):
    # Returns {client name: (X_test, Y_test)} prepared exactly as the training data of that run
    subfolders = sorted(glob.glob(os.path.join(clients_folder, "*", "")))
    test_sets = {}
    scaler_file = os.path.join(run_folder, "csv-features-scaler.npz")
    for subfolder in subfolders:
        name = os.path.basename(os.path.normpath(subfolder))
        if has_csv_files(subfolder):
            files = sorted(glob.glob(os.path.join(subfolder, "*-test.csv")))
            if len(files) == 0:
                print("No test set for client " + name + ": skipped")
                continue
            # same cleaning, same features and same min/max values (from the training sets) as in training
            scaler = np.load(scaler_file)
            features = list(scaler['feature_names'])
            X_list, Y_list = [], []
            for f in files:
                X, Y = load_csv_file(f, label_column)
                X_list.append(X[features])
                Y_list.append(Y)
            X = pd.concat(X_list, axis=0).to_numpy(dtype=np.float32)
            test_sets[name] = (normalize_csv_features(X, scaler['mins'], scaler['maxs']), np.concatenate(Y_list))
        else:
            try:
                X, Y, _, _, _ = load_set(subfolder, "test", 0)
                test_sets[name] = (X, Y)
            except Exception as e:
                print("No test set for client " + name + ": " + str(e))
    return test_sets


def metrics(Y_true, Y_pred):
    tn, fp, fn, tp = confusion_matrix(Y_true, Y_pred, labels=[0, 1]).ravel()
    return {'F1': f1_score(Y_true, Y_pred, zero_division=0),
            'Precision': precision_score(Y_true, Y_pred, zero_division=0),
            'Recall(TPR)': recall_score(Y_true, Y_pred, zero_division=0),
            'FPR': fp / (fp + tn) if (fp + tn) > 0 else 0.0,
            'Accuracy': (tp + tn) / (tp + tn + fp + fn),
            'Benign': int(tn + fp), 'Attack': int(tp + fn), 'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn)}


def training_stats(run_folder):
    # rounds, client-rounds and training time of the run, from the log written by flad_training.py.
    # Time(sec) of a round is the training time of the slowest client in that round (clients train in parallel)
    path = os.path.join(run_folder, "federated-tuning.csv")
    if not os.path.isfile(path):
        return {}
    log = pd.read_csv(path)
    if len(log) == 0:
        return {}
    # the last row describes the saved (best) model: average and std of its F1 over the clients' VALIDATION sets,
    # i.e. the metrics of the paper's Table 5
    return {'Rounds': int(log['Round'].iloc[-1]), 'ClientRounds': int(log['TotalClientRounds'].iloc[-1]),
            'TrainingTime(sec)': float(log['Time(sec)'].sum()), 'BestValF1': float(log['F1'].iloc[-1]),
            'BestValF1Std': float(log['F1_std'].iloc[-1])}


def evaluate_run(run_folder, clients_folder, label_column=None):
    models = glob.glob(os.path.join(run_folder, "*-global-model.keras"))
    if len(models) == 0:
        return None
    model = tf.keras.models.load_model(models[0], compile=False)
    test_sets = load_test_sets(clients_folder, run_folder, label_column)

    rows, all_true, all_pred = [], [], []
    for name, (X, Y) in test_sets.items():
        Y_pred = (np.squeeze(model.predict(X, batch_size=2048, verbose=0), axis=-1) > THRESHOLD).astype(int)
        rows.append(dict({'Client': name}, **metrics(Y, Y_pred)))
        all_true.append(Y)
        all_pred.append(Y_pred)

    table = pd.DataFrame(rows)
    # Average over clients (each client counts the same, like the paper's average F1)
    avg = {'Client': 'AVERAGE'}
    for col in ['F1', 'Precision', 'Recall(TPR)', 'FPR', 'Accuracy']:
        avg[col] = table[col].mean()
    # All test samples pooled together (large clients count more)
    pooled = dict({'Client': 'POOLED'}, **metrics(np.concatenate(all_true), np.concatenate(all_pred)))
    table = pd.concat([table, pd.DataFrame([avg, pooled])], ignore_index=True)
    for key, value in training_stats(run_folder).items():
        table[key] = value
    table.to_csv(os.path.join(run_folder, "test-results.csv"), index=False)
    return table


def main(argv):
    parser = argparse.ArgumentParser(description='Evaluates FLAD global models on the clients\' test sets',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-c', '--clients', type=str, required=True, help='Folder with the clients (same as for training)')
    parser.add_argument('-r', '--runs', type=str, required=True,
                        help='A run folder, or a folder containing run folders')
    parser.add_argument('-l', '--label_column', type=str, default=None, help='Label column of the CSV files')
    args = parser.parse_args(argv)

    run_folders = [args.runs] if glob.glob(os.path.join(args.runs, "*-global-model.keras")) else \
        sorted(os.path.dirname(m) for m in glob.glob(os.path.join(args.runs, "*", "*-global-model.keras")))
    if len(run_folders) == 0:
        print("No trained model found in " + args.runs)
        sys.exit(-1)

    for run in run_folders:
        table = evaluate_run(run, args.clients, args.label_column)
        avg = table[table['Client'] == 'AVERAGE'].iloc[0]
        print(os.path.basename(os.path.normpath(run)) + " | avg F1 " + '{:.4f}'.format(avg['F1']) +
              " | avg TPR " + '{:.4f}'.format(avg['Recall(TPR)']) + " | avg FPR " + '{:.4f}'.format(avg['FPR']) +
              " | saved " + os.path.join(run, "test-results.csv"))


if __name__ == "__main__":
    main(sys.argv[1:])
