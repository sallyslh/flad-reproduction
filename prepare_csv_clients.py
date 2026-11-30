# Prepares FLAD client folders from large CICFlowMeter CSV files (e.g. CIC-DDoS2019).
#
# For every client, the script:
#   1. reads the client's CSV file in chunks (the files are several GB),
#   2. draws a uniform random sample of benign rows and of attack rows from the WHOLE file
#      (not just the first rows, which all come from the same few minutes of traffic),
#   3. balances the client to 50% benign / 50% attack, as in the FLAD paper,
#   4. splits it into training, validation and test sets as in the paper (Table 3):
#      10% test, then 10% of the rest for validation, the remaining 81% for training,
#   5. saves <out>/<NN>-<name>/<name>-train.csv, -val.csv and -test.csv.
#
# Optionally (--test_client), the test set of a client is taken from a DIFFERENT file, e.g.
# the second day of CIC-DDoS2019. Training and validation then come from the first file only.
#
# Cleaning (dropping identifier columns, replacing Infinity/blank values, scaling to 0-1) is
# NOT done here: flad_main.py does it when it loads the client folders (util_functions.py).
# Rows are saved exactly as they appear in the original files.
#
# Example:
#   python prepare_csv_clients.py -o csv_clients --client DNS="D:/CSV-01-12/01-12/DrDoS_DNS.csv"
#          --client LDAP="D:/CSV-01-12/01-12/DrDoS_LDAP.csv"

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

from util_functions import find_label_column, CSV_BENIGN_VALUES, CSV_DROP_COLUMNS

TEST_FRACTION = 0.1  # paper: 90% train / 10% test
VAL_FRACTION = 0.1   # paper: 10% of the training set held out for validation
CHUNK_ROWS = 500000  # rows read at once, to keep memory low on multi-GB files


def is_benign(labels):
    # True where the label means benign traffic (same rule as the FLAD CSV loader)
    if pd.api.types.is_numeric_dtype(labels):
        return (labels == 0).to_numpy()
    return labels.astype(str).str.strip().str.lower().isin(CSV_BENIGN_VALUES).to_numpy()


def keep_smallest(kept, candidates, cap):
    # Keeps the `cap` rows with the smallest random key. Because each row gets a uniform random
    # key, the rows kept at the end are a uniform random sample of all the rows seen.
    if len(candidates) == 0:
        return kept
    merged = candidates if kept is None else pd.concat([kept, candidates], ignore_index=True)
    if len(merged) > cap:
        merged = merged.nsmallest(cap, '_key')
    return merged


def sample_file(path, max_per_class, rng, label_column=None, max_rows=None, attack_labels=None):
    # One pass over the file. Returns a random sample of at most max_per_class benign rows and at
    # most max_per_class attack rows, plus the total number of benign/attack rows in the file.
    # If attack_labels is given (set of lower-case label values), attack rows with any other label
    # are discarded: e.g. UDPLag.csv also contains WebDDoS rows.
    benign, attack = None, None
    n_benign, n_attack, n_rows, n_dropped = 0, 0, 0, 0
    label = None
    t0 = time.time()

    reader = pd.read_csv(path, chunksize=CHUNK_ROWS, nrows=max_rows, low_memory=False, skipinitialspace=True)
    for chunk in reader:
        chunk.columns = [str(c).strip() for c in chunk.columns]
        if label is None:
            label = find_label_column(list(chunk.columns), label_column)
        chunk = chunk.dropna(subset=[label])
        n_rows += len(chunk)
        mask = is_benign(chunk[label])
        if attack_labels is not None:
            wanted = chunk[label].astype(str).str.strip().str.lower().isin(attack_labels).to_numpy()
            n_dropped += int((~mask & ~wanted).sum())
            chunk, mask = chunk[mask | wanted].copy(), mask[mask | wanted]
        chunk['_key'] = rng.random(len(chunk))

        n_benign += int(mask.sum())
        n_attack += int((~mask).sum())
        benign = keep_smallest(benign, chunk[mask], max_per_class)
        attack = keep_smallest(attack, chunk[~mask], max_per_class)
        print("  " + os.path.basename(path) + ": " + str(n_rows) + " rows read (" +
              str(n_benign) + " benign, " + str(n_attack) + " attack" +
              (", " + str(n_dropped) + " other attacks discarded" if n_dropped > 0 else "") + ") " +
              '{:.0f}'.format(time.time() - t0) + "s", flush=True)

    if benign is None or attack is None:
        raise ValueError(path + " must contain both benign and attack rows "
                         "(benign: " + str(n_benign) + ", attack: " + str(n_attack) + ")")
    return benign, attack, n_benign, n_attack


def drop_duplicates(df, label):
    # Removes rows whose FEATURES are identical to another row of the same class. Identifier columns
    # (flow ID, IPs, source port, timestamp...) are ignored, because the model never sees them: two flows
    # that differ only by their identifiers look exactly the same to the detector.
    features = [c for c in df.columns if c.lower() not in CSV_DROP_COLUMNS and c not in (label, '_key')]
    before = len(df)
    df = df.drop_duplicates(subset=features)
    return df, before - len(df)


def balance(benign, attack):
    # Same number of benign and attack rows: the smaller class decides the size.
    # Taking the smallest keys keeps the sample uniformly random.
    n = min(len(benign), len(attack))
    return benign.nsmallest(n, '_key'), attack.nsmallest(n, '_key')


def split(df, fraction, rng):
    # Random split that keeps the 50/50 balance in both parts (stratified by class)
    parts_a, parts_b = [], []
    for _, group in df.groupby('_class'):
        idx = rng.permutation(len(group))
        n_b = int(round(len(group) * fraction))
        parts_b.append(group.iloc[idx[:n_b]])
        parts_a.append(group.iloc[idx[n_b:]])
    return pd.concat(parts_a), pd.concat(parts_b)


def shuffled(df, rng):
    return df.iloc[rng.permutation(len(df))].drop(columns=['_key', '_class'])


def parse_labels(text):
    if '=' not in text:
        raise argparse.ArgumentTypeError("use NAME=LABEL[,LABEL...], e.g. WebDDoS=WebDDoS")
    name, labels = text.split('=', 1)
    return name.strip(), {l.strip().lower() for l in labels.split(',') if l.strip() != ''}


def parse_client(text):
    if '=' not in text:
        raise argparse.ArgumentTypeError("use NAME=PATH, e.g. DNS=C:/data/DrDoS_DNS.csv")
    name, path = text.split('=', 1)
    name, path = name.strip(), path.strip().strip('"')
    if name == '' or not os.path.isfile(path):
        raise argparse.ArgumentTypeError("file not found: " + path)
    return name, path


def main(argv):
    parser = argparse.ArgumentParser(
        description='Builds balanced FLAD client folders (train/val/test CSV) from large CSV flow files',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-o', '--output_folder', type=str, required=True,
                        help='Folder where the client subfolders are created')
    parser.add_argument('--client', type=parse_client, action='append', required=True,
                        help='One client: NAME=PATH_TO_CSV. Repeat the option for every client')
    parser.add_argument('--test_client', type=parse_client, action='append', default=[],
                        help='Optional: NAME=PATH_TO_CSV to take the test set of client NAME from another '
                             'file (e.g. the other day of CIC-DDoS2019) instead of a random split')
    parser.add_argument('-a', '--attack_label', type=parse_labels, action='append', default=[],
                        help='Optional: NAME=LABEL[,LABEL...] keeps only these attack labels for client NAME '
                             '(other attack rows in its files are discarded). Default: every non-benign row')
    parser.add_argument('-d', '--dedup', action='store_true',
                        help='Remove rows with identical features (ignoring identifier columns) within each class '
                             'BEFORE balancing and splitting, so that no test row is a copy of a training row')
    parser.add_argument('-m', '--max_per_class', type=int, default=50000,
                        help='Max benign and max attack rows kept per client (before balancing)')
    parser.add_argument('-S', '--rn_seed', type=int, default=0,
                        help='Seed for the random sampling and splits')
    parser.add_argument('-l', '--label_column', type=str, default=None,
                        help='Name of the label column (default: auto-detect, e.g. "Label")')
    parser.add_argument('-n', '--max_rows', type=int, default=None,
                        help='Read only the first N rows of each file (for quick tests only: not a random sample)')
    args = parser.parse_args(argv)

    names = [name for name, _ in args.client]
    if len(set(names)) != len(names):
        parser.error("client names must be unique")
    test_files = dict(args.test_client)
    attack_labels = dict(args.attack_label)
    for option, mapping in (('--test_client', test_files), ('--attack_label', attack_labels)):
        for name in mapping:
            if name not in names:
                parser.error(option + " " + name + " does not match any --client name")

    rng = np.random.default_rng(args.rn_seed)
    os.makedirs(args.output_folder, exist_ok=True)
    summary = []

    for index, (name, path) in enumerate(args.client):
        print("Client " + name + " <- " + path, flush=True)
        labels = attack_labels.get(name)
        benign, attack, n_benign, n_attack = sample_file(path, args.max_per_class, rng, args.label_column,
                                                         args.max_rows, labels)
        dup_benign, dup_attack = 0, 0
        if args.dedup:
            label = find_label_column(list(benign.columns), args.label_column)
            benign, dup_benign = drop_duplicates(benign, label)
            attack, dup_attack = drop_duplicates(attack, label)
            print("  duplicates removed: " + str(dup_benign) + " benign, " + str(dup_attack) + " attack (of the sampled rows)", flush=True)
        benign, attack = balance(benign, attack)
        benign['_class'], attack['_class'] = 0, 1
        data = pd.concat([benign, attack], ignore_index=True)

        if name in test_files:
            print("  test set of " + name + " <- " + test_files[name], flush=True)
            t_benign, t_attack, _, _ = sample_file(test_files[name], args.max_per_class, rng, args.label_column,
                                                   args.max_rows, labels)
            if args.dedup:
                t_label = find_label_column(list(t_benign.columns), args.label_column)
                t_benign, _ = drop_duplicates(t_benign, t_label)
                t_attack, _ = drop_duplicates(t_attack, t_label)
            t_benign, t_attack = balance(t_benign, t_attack)
            t_benign['_class'], t_attack['_class'] = 0, 1
            test = pd.concat([t_benign, t_attack], ignore_index=True)
            rest = data
            test_source = test_files[name]
        else:
            rest, test = split(data, TEST_FRACTION, rng)
            test_source = path
        train, val = split(rest, VAL_FRACTION, rng)

        folder = os.path.join(args.output_folder, '{:02d}'.format(index) + '-' + name)
        os.makedirs(folder, exist_ok=True)
        for set_name, df in (('train', train), ('val', val), ('test', test)):
            shuffled(df, rng).to_csv(os.path.join(folder, name + '-' + set_name + '.csv'), index=False)

        row = {'Client': name, 'Source': path, 'TestSource': test_source,
               'FileBenign': n_benign, 'FileAttack': n_attack,
               'DupRemovedBenign': dup_benign, 'DupRemovedAttack': dup_attack,
               'Train': len(train), 'Val': len(val), 'Test': len(test),
               'TrainBenign': int((train['_class'] == 0).sum()), 'TrainAttack': int((train['_class'] == 1).sum()),
               'TestBenign': int((test['_class'] == 0).sum()), 'TestAttack': int((test['_class'] == 1).sum())}
        summary.append(row)
        print("  saved " + folder + " | train " + str(row['Train']) + ", val " + str(row['Val']) +
              ", test " + str(row['Test']) + " (50% benign / 50% attack)", flush=True)

    summary_file = os.path.join(args.output_folder, 'prepare-summary.csv')
    pd.DataFrame(summary).to_csv(summary_file, index=False)
    with open(os.path.join(args.output_folder, 'prepare-command.txt'), 'w') as f:
        f.write('python prepare_csv_clients.py ' + ' '.join('"' + a + '"' if ' ' in a else a for a in argv) + '\n')
    print("Summary saved in " + summary_file)


if __name__ == "__main__":
    main(sys.argv[1:])
