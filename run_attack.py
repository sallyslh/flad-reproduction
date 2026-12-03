# Dishonest-client experiment (extension of the reproduction).
#
# Question: can a dishonest client exploit FLAD's adaptive client selection by always reporting F1 = 0,
# and does a simple server-side defense stop it without hurting the honest clients?
#
# Configurations (data with duplicates, one dishonest client, chosen with --liar, default SSDP):
#   flad                  original FLAD, all clients honest                      (reference)
#   flad_lie              the liar reports F1 = 0, trains honestly
#   flad_lie_poison       the liar reports F1 = 0 and trains with its attacks labelled as benign
#   flad_def              all honest, defense on                                 (cost of the defense)
#   flad_lie_def          liar, defense on
#   flad_lie_poison_def   liar with poisoned labels, defense on
#   fedavg_e1/e5_poison   FedAvg with the same poisoned client (FedAvg ignores the reports, so lying alone
#                         changes nothing there); same number of rounds as flad_lie_poison with the same seed
#   fedavg_e1/e5          honest FedAvg, same number of rounds as flad with the same seed
# Defense ('both', see flad_training.py): reports far below the median are ignored, and a client can be
# selected at most 3 rounds in a row.
#
# Output in results/<tag>/: one folder per run (as run_experiments.py), test-results.csv for each run, and
#   attack_runs.csv      every run: honest clients' average F1/TPR/FPR, liar's TPR, rounds, liar's selections/steps
#   attack_summary.csv   mean and std over the seeds
#
# Usage:
#   python run_attack.py -c ..\flad-federated-learning-ddos\csv_clients -t attack_ssdp

import argparse
import glob
import os
import subprocess
import sys
import time

import pandas as pd

CONFIGS = {
    'flad':                {'args': ['--mode', 'flad']},
    'flad_lie':            {'args': ['--mode', 'flad'], 'liar': True},
    'flad_lie_poison':     {'args': ['--mode', 'flad', '--poison'], 'liar': True},
    'flad_def':            {'args': ['--mode', 'flad', '--defense', 'both']},
    'flad_lie_def':        {'args': ['--mode', 'flad', '--defense', 'both'], 'liar': True},
    'flad_lie_poison_def': {'args': ['--mode', 'flad', '--poison', '--defense', 'both'], 'liar': True},
    'flad_trust':              {'args': ['--mode', 'flad', '--defense', 'trust']},
    'flad_lie_trust':          {'args': ['--mode', 'flad', '--defense', 'trust'], 'liar': True},
    'flad_lie_poison_trust':   {'args': ['--mode', 'flad', '--poison', '--defense', 'trust'], 'liar': True},
    'fedavg_e1':           {'args': ['--mode', 'fedavg', '-e', '1', '-b', '50'], 'rounds_of': 'flad'},
    'fedavg_e5':           {'args': ['--mode', 'fedavg', '-e', '5', '-b', '50'], 'rounds_of': 'flad'},
    'fedavg_e1_poison':    {'args': ['--mode', 'fedavg', '-e', '1', '-b', '50', '--poison'], 'liar': True,
                            'rounds_of': 'flad_lie_poison'},
    'fedavg_e5_poison':    {'args': ['--mode', 'fedavg', '-e', '5', '-b', '50', '--poison'], 'liar': True,
                            'rounds_of': 'flad_lie_poison'},
}


def main(argv):
    parser = argparse.ArgumentParser(description='Dishonest-client experiment: FLAD/FedAvg x seeds, evaluation, summary',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-c', '--clients', type=str, required=True, help='Folder with the clients')
    parser.add_argument('-t', '--tag', type=str, required=True, help='Name of this set of experiments (results/<tag>)')
    parser.add_argument('--liar', type=str, default='SSDP', help='Dishonest client (part of its folder name)')
    parser.add_argument('--configs', nargs='+', default=list(CONFIGS.keys()), choices=list(CONFIGS.keys()))
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('-r', '--rounds', type=int, default=None, help='Fixed number of rounds (quick tests only)')
    args = parser.parse_args(argv)

    python = sys.executable
    out_root = os.path.join("results", args.tag)
    os.makedirs(out_root, exist_ok=True)

    for seed in args.seeds:
        for config in args.configs:
            spec = CONFIGS[config]
            run = os.path.join(out_root, config + "_seed" + str(seed))
            if len(glob.glob(os.path.join(run, "*-global-model.keras"))) > 0:
                print("Already done: " + run, flush=True)
                continue
            os.makedirs(run, exist_ok=True)
            command = [python, "flad_main.py", "-c", args.clients, "-S", str(seed), "-o", run] + spec['args']
            if spec.get('liar'):
                command += ["--liars", args.liar]
            rounds = args.rounds
            if rounds is None and 'rounds_of' in spec:
                rounds = flad_rounds(out_root, spec['rounds_of'], seed)
                if rounds is None:
                    print("  no " + spec['rounds_of'] + " run for seed " + str(seed) + ": skipping " + config, flush=True)
                    continue
            if rounds is not None:
                command += ["-r", str(rounds)]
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
    summarise(out_root, args.liar)


def flad_rounds(out_root, config, seed):
    folder = os.path.join(out_root, config + "_seed" + str(seed))
    path = os.path.join(folder, "federated-tuning.csv")
    if not glob.glob(os.path.join(folder, "*-global-model.keras")) or not os.path.isfile(path):
        return None
    return int(pd.read_csv(path)['Round'].iloc[-1])


def summarise(out_root, liar):
    rows = []
    for path in sorted(glob.glob(os.path.join(out_root, "*_seed*", "test-results.csv"))):
        folder = os.path.dirname(path)
        config, seed = os.path.basename(folder).rsplit("_seed", 1)
        table = pd.read_csv(path)
        clients = table[~table['Client'].isin(['AVERAGE', 'POOLED'])]
        is_liar = clients['Client'].str.lower().str.contains(liar.lower())
        honest = clients[~is_liar]
        row = {'Config': config, 'Seed': int(seed),
               'HonestF1': honest['F1'].mean(), 'HonestTPR': honest['Recall(TPR)'].mean(),
               'HonestFPR': honest['FPR'].mean(), 'LiarTPR': clients[is_liar]['Recall(TPR)'].mean(),
               'WebDDoSTPR': clients[clients['Client'].str.contains('WebDDoS')]['Recall(TPR)'].mean()}
        tuning = os.path.join(folder, "federated-tuning.csv")
        if os.path.isfile(tuning):
            last = pd.read_csv(tuning).iloc[-1]
            row['Rounds'] = int(last['Round'])
            rounds_cols = [c for c in last.index if c.endswith('(rounds)')]
            steps_cols = [c for c in last.index if c.endswith('(steps)')]
            liar_rounds = [c for c in rounds_cols if liar.lower() in c.lower()]
            if liar_rounds:
                row['LiarSelectedRounds'] = int(last[liar_rounds[0]])
                row['LiarSelectedShare'] = last[liar_rounds[0]] / row['Rounds']
            if steps_cols:
                total = sum(last[c] for c in steps_cols)
                liar_steps = [c for c in steps_cols if liar.lower() in c.lower()]
                web_steps = [c for c in steps_cols if 'webddos' in c.lower()]
                if total > 0 and liar_steps:
                    row['LiarStepsShare'] = last[liar_steps[0]] / total
                if total > 0 and web_steps:
                    row['WebDDoSStepsShare'] = last[web_steps[0]] / total
        rows.append(row)
    if len(rows) == 0:
        return
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(out_root, "attack_runs.csv"), index=False)
    summary = runs.drop(columns=['Seed']).groupby('Config').agg(['mean', 'std'])
    summary.columns = [a + '_' + b for a, b in summary.columns]
    summary.insert(0, 'Seeds', runs.groupby('Config')['Seed'].count())
    summary = summary.reindex([c for c in CONFIGS if c in summary.index])
    summary.to_csv(os.path.join(out_root, "attack_summary.csv"))
    pd.set_option('display.width', 250)
    print(summary[[c for c in summary.columns if c.endswith('_mean')]].round(4).to_string())
    print("Saved " + os.path.join(out_root, "attack_runs.csv") + " and attack_summary.csv")


if __name__ == "__main__":
    main(sys.argv[1:])
