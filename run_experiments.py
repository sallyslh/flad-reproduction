# Runs the reproduction experiments: every training configuration with every seed, then the final
# exam on the test sets (flad_evaluate.py), then a summary table averaged over the seeds.
#
# Configurations (paper, Section 8 and Table 6):
#   flad       FLAD: adaptive client selection, adaptive epochs (1-5) and steps (10-1000)
#   fedavg_e1  FedAvg: random 80% of the clients per round, E=1 local epoch,  batch size B=50
#   fedavg_e5  FedAvg: random 80% of the clients per round, E=5 local epochs, batch size B=50
# As in the paper (Section 8.1.1): FLAD trains until the average validation F1 has not improved for
# 25 rounds (PATIENCE); FedAvg is then trained for the SAME number of rounds as the FLAD run with the
# same seed (option --no_match_rounds lets FedAvg use the patience rule instead).
#
# Output, for a run tag such as "csv_dup":
#   results/csv_dup/<config>_seed<S>/     model, training logs (train.log, federated-tuning.csv), test-results.csv
#   results/csv_dup/summary.csv           mean and std over the seeds, one row per configuration
#   results/csv_dup/per_client_tpr.csv    TPR on each client's test set (mean over seeds), as in paper Table 6
# Runs that already have a trained model are not repeated, so the script can be stopped and restarted.
#
# Usage:
#   python run_experiments.py -c csv_clients -t csv_dup
#   python run_experiments.py -c csv_clients -t csv_dup --configs flad --seeds 0

import argparse
import glob
import os
import subprocess
import sys
import time

import pandas as pd

CONFIGS = {
    'flad':      ['--mode', 'flad'],
    'fedavg_e1': ['--mode', 'fedavg', '-e', '1', '-b', '50'],
    'fedavg_e5': ['--mode', 'fedavg', '-e', '5', '-b', '50'],
}


def main(argv):
    parser = argparse.ArgumentParser(description='Runs FLAD/FedAvg x seeds, evaluates on the test sets, summarises',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-c', '--clients', type=str, required=True, help='Folder with the clients')
    parser.add_argument('-t', '--tag', type=str, required=True, help='Name of this set of experiments (results/<tag>)')
    parser.add_argument('--configs', nargs='+', default=list(CONFIGS.keys()), choices=list(CONFIGS.keys()))
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('-r', '--rounds', type=int, default=None,
                        help='Fixed number of rounds (for quick tests only; default: patience-based stop as in the paper)')
    parser.add_argument('--no_match_rounds', action='store_true',
                        help='FedAvg stops with the patience rule instead of using the number of rounds of FLAD')
    parser.add_argument('-n', '--max_rows', type=int, default=None, help='Passed to flad_main.py (CSV clients)')
    parser.add_argument('-D', '--drop_features', type=str, default=None,
                        help='Passed to flad_main.py: comma-separated features to leave out (pitfall P4 test)')
    args = parser.parse_args(argv)

    python = sys.executable
    out_root = os.path.join("results", args.tag)
    os.makedirs(out_root, exist_ok=True)

    # seed by seed, so that a complete comparison of the configurations is available after the first seed
    for seed in args.seeds:
        for config in args.configs:
            run = os.path.join(out_root, config + "_seed" + str(seed))
            if len(glob.glob(os.path.join(run, "*-global-model.keras"))) > 0:
                print("Already done: " + run, flush=True)
                continue
            os.makedirs(run, exist_ok=True)
            command = [python, "flad_main.py", "-c", args.clients, "-S", str(seed), "-o", run] + CONFIGS[config]
            rounds = args.rounds
            if rounds is None and config != 'flad' and not args.no_match_rounds:
                rounds = flad_rounds(out_root, seed)
                if rounds is None:
                    print("  no FLAD run for seed " + str(seed) + ": " + config + " uses the patience rule", flush=True)
            if rounds is not None:
                command += ["-r", str(rounds)]
            if args.max_rows is not None:
                command += ["-n", str(args.max_rows)]
            if args.drop_features:
                command += ["-D", args.drop_features]
            with open(os.path.join(run, "command.txt"), "w") as f:
                f.write(" ".join(command) + "\n")
            print(time.strftime("%H:%M:%S") + " training " + run, flush=True)
            t0 = time.time()
            with open(os.path.join(run, "train.log"), "w") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode != 0:
                print("  FAILED (see " + os.path.join(run, "train.log") + ")", flush=True)
                continue
            print("  done in " + '{:.0f}'.format(time.time() - t0) + "s", flush=True)

    print(time.strftime("%H:%M:%S") + " evaluating on the test sets", flush=True)
    subprocess.run([python, "flad_evaluate.py", "-c", args.clients, "-r", out_root], check=True)
    summarise(out_root)


def flad_rounds(out_root, seed):
    # number of rounds of the finished FLAD run with this seed
    path = os.path.join(out_root, "flad_seed" + str(seed), "federated-tuning.csv")
    if not glob.glob(os.path.join(out_root, "flad_seed" + str(seed), "*-global-model.keras")) or not os.path.isfile(path):
        return None
    return int(pd.read_csv(path)['Round'].iloc[-1])


def summarise(out_root):
    rows, per_client = [], []
    for path in sorted(glob.glob(os.path.join(out_root, "*_seed*", "test-results.csv"))):
        run = os.path.basename(os.path.dirname(path))
        config, seed = run.rsplit("_seed", 1)
        table = pd.read_csv(path)
        avg = table[table['Client'] == 'AVERAGE'].iloc[0]
        row = {'Config': config, 'Seed': int(seed)}
        for col in ['F1', 'Precision', 'Recall(TPR)', 'FPR', 'Rounds', 'ClientRounds', 'TrainingTime(sec)', 'BestValF1', 'BestValF1Std']:
            if col in avg:
                row[col] = avg[col]
        rows.append(row)
        for _, r in table[~table['Client'].isin(['AVERAGE', 'POOLED'])].iterrows():
            per_client.append({'Config': config, 'Seed': int(seed), 'Client': r['Client'], 'TPR': r['Recall(TPR)'],
                               'FPR': r['FPR'], 'F1': r['F1']})
    if len(rows) == 0:
        return
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(out_root, "all_runs.csv"), index=False)
    summary = runs.drop(columns=['Seed']).groupby('Config').agg(['mean', 'std'])
    summary.columns = [a + '_' + b for a, b in summary.columns]
    summary.insert(0, 'Seeds', runs.groupby('Config')['Seed'].count())
    summary.to_csv(os.path.join(out_root, "summary.csv"))
    tpr = pd.DataFrame(per_client).pivot_table(index='Client', columns='Config', values='TPR', aggfunc='mean')
    tpr.to_csv(os.path.join(out_root, "per_client_tpr.csv"))
    pd.set_option('display.width', 200)
    print(summary.round(4).to_string())
    print("Saved " + os.path.join(out_root, "summary.csv") + " and per_client_tpr.csv")


if __name__ == "__main__":
    main(sys.argv[1:])
