# Copyright (c) 2026 @ FBK - Fondazione Bruno Kessler
# Author: Roberto Doriguzzi-Corin
# Project: FLAD, Adaptive Federated Learning for DDoS Attack Detection
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import numpy as np
import h5py
import glob
import scipy.stats
from collections import OrderedDict
import pandas as pd
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
import random as rn

def load_dataset(path):
    filename = glob.glob(path)[0]
    dataset = h5py.File(filename, "r")
    set_x_orig = np.array(dataset["set_x"][:])  # features-
    set_y_orig = np.array(dataset["set_y"][:])  # labels

    if len(set_x_orig.shape) == 3: # array-like data with no channels
        X_train = np.reshape(set_x_orig, (set_x_orig.shape[0], set_x_orig.shape[1], set_x_orig.shape[2], 1))
    else:
        X_train = set_x_orig
    Y_train = set_y_orig#.reshape((1, set_y_orig.shape[0]))

    return X_train, Y_train

def load_set(folder_path,set_type,seed):
    set_list = []
    time_window = 0
    max_flow_len = 0
    dataset_name = 0
    subfolders = glob.glob(folder_path + "/*/")
    if len(subfolders) == 0:  # for the case in which the is only one folder, and this folder is args.train[0]
        subfolders = [folder_path + "/"]
    else:
        subfolders = sorted(subfolders)
    for dataset_folder in subfolders:
        dataset_folder = dataset_folder.replace("//", "/")  # remove double slashes when needed
        files = glob.glob(dataset_folder + "/*" + '-' + set_type + '.hdf5')

        for file in files:
            filename = os.path.basename(file).strip()
            tw = int(filename.split('-')[0].strip().replace('t', ''))
            mfl = int(filename.split('-')[1].strip().replace('n', ''))
            dn = filename.split('-')[2].strip()
            if time_window == 0:
                time_window = tw
            else:
                if tw != time_window:
                    print("Mismatching time window size among datasets!")
                    return None
            if max_flow_len == 0:
                max_flow_len = mfl
            else:
                if mfl != max_flow_len:
                    print("Mismatching flow length size among datasets!")
                    return None
            if dataset_name == 0:
                dataset_name = dn
            else:
                if dn != dataset_name:
                    print("Mismatching dataset type among datasets!")
                    return None

            set_list.append(load_dataset(file))

    # Concatenation of all the training and validation sets
    X = set_list[0][0]
    Y = set_list[0][1]
    for n in range(1, len(set_list)):
        X = np.concatenate((X, set_list[n][0]), axis=0)
        Y = np.concatenate((Y, set_list[n][1]), axis=0)

    X, Y = shuffle(X, Y,random_state=seed)

    return X,Y, time_window, max_flow_len, dataset_name

# ---------------------------------------------------------------------------
# CSV datasets
# ---------------------------------------------------------------------------
# Each client folder contains one or more CSV files of flow records (one row per
# flow, one column per feature, plus a label column), e.g. the CICFlowMeter CSV
# files distributed with CIC-IDS2017/CIC-DDoS2019.
#   - If the folder contains "*-train.csv" and "*-val.csv" files, they are used as they are.
#   - Otherwise all the CSV files (except "*-test.csv") are merged and split into
#     training and validation sets (stratified, CSV_VAL_FRACTION for validation).

CSV_VAL_FRACTION = 0.1
CSV_LABEL_CANDIDATES = ['label', 'class', 'attack', 'target', 'y']
# label values (lower case) that mean "benign traffic". Everything else is DDoS (1)
CSV_BENIGN_VALUES = {'benign', 'normal', 'legitimate', 'background', '0', '0.0', 'false'}
# columns (lower case) that identify a flow rather than describing it: never used as features
CSV_DROP_COLUMNS = {'unnamed: 0', 'flow id', 'source ip', 'src ip', 'destination ip', 'dst ip',
                    'source port', 'src port', 'timestamp', 'simillarhttp'}

def has_csv_files(folder_path):
    return len(glob.glob(os.path.join(folder_path, "*.csv"))) > 0

def find_label_column(columns, label_column=None):
    lower = {c.lower(): c for c in columns}
    if label_column is not None:
        if label_column.strip().lower() in lower:
            return lower[label_column.strip().lower()]
        raise ValueError("Label column '" + label_column + "' not found. Columns: " + ", ".join(columns))
    for candidate in CSV_LABEL_CANDIDATES:
        if candidate in lower:
            return lower[candidate]
    raise ValueError("No label column found (tried: " + ", ".join(CSV_LABEL_CANDIDATES) +
                     "). Use option --label_column to indicate it.")

# Loads a CSV file and returns the numeric features (DataFrame) and the binary labels (0=benign, 1=DDoS)
def load_csv_file(path, label_column=None, max_rows=None):
    df = pd.read_csv(path, nrows=max_rows, low_memory=False, skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]
    label = find_label_column(list(df.columns), label_column)
    df = df.dropna(subset=[label])

    if pd.api.types.is_numeric_dtype(df[label]):
        Y = (df[label] != 0).astype(np.int64).to_numpy()
    else:
        Y = (~df[label].astype(str).str.strip().str.lower().isin(CSV_BENIGN_VALUES)).astype(np.int64).to_numpy()

    X = df.drop(columns=[label] + [c for c in df.columns if c.lower() in CSV_DROP_COLUMNS])
    X = X.select_dtypes(include=[np.number, bool]).astype(np.float32)  # numeric features only
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)  # e.g. "Infinity" in "Flow Bytes/s"
    return X, Y

def load_csv_files(files, label_column=None, max_rows=None):
    X_list = []
    Y_list = []
    for file in files:
        X, Y = load_csv_file(file, label_column, max_rows)
        X_list.append(X)
        Y_list.append(Y)
    X = pd.concat(X_list, axis=0, join='inner', ignore_index=True)  # features common to all the files
    return X, np.concatenate(Y_list, axis=0)

# Loads training and validation sets of a client from the CSV files in its folder
def load_csv_client(folder_path, seed, label_column=None, max_rows=None):
    files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))
    train_files = [f for f in files if f.lower().endswith('-train.csv')]
    val_files = [f for f in files if f.lower().endswith('-val.csv')]

    if len(train_files) > 0 and len(val_files) > 0:
        X_train, Y_train = load_csv_files(train_files, label_column, max_rows)
        X_val, Y_val = load_csv_files(val_files, label_column, max_rows)
        X_val = X_val[X_train.columns]
    else:
        files = [f for f in files if not f.lower().endswith('-test.csv')]
        X, Y = load_csv_files(files, label_column, max_rows)
        _, counts = np.unique(Y, return_counts=True)
        stratify = Y if len(counts) > 1 and counts.min() >= 2 else None
        X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=CSV_VAL_FRACTION,
                                                          random_state=seed, stratify=stratify)

    return X_train, Y_train, X_val, Y_val

# Loads the CSV datasets of all the clients. The features are normalised between 0 and 1 using the
# same min/max values for all the clients (computed on the training sets), so that the clients
# feed the shared global model with consistently-scaled inputs.
# Samples are returned with shape (1, n_features, 1), i.e. a "flow" of one row, which is
# compatible with both the mlp and the cnn models.
def load_csv_clients(subfolders, seed, label_column=None, max_rows=None, drop_features=None):
    # drop_features: names of extra features to leave out (e.g. to test whether the model relies on them)
    raw_clients = []
    feature_names = None
    drop = {f.strip().lower() for f in (drop_features or [])}
    for subfolder in subfolders:
        if has_csv_files(subfolder) == False:
            continue
        X_train, Y_train, X_val, Y_val = load_csv_client(subfolder, seed, label_column, max_rows)
        if feature_names is None:
            unknown = drop - {c.lower() for c in X_train.columns}
            if len(unknown) > 0:
                raise ValueError("Unknown features in drop list: " + ", ".join(sorted(unknown)))
            feature_names = [c for c in X_train.columns if c.lower() not in drop]
        missing = [c for c in feature_names if c not in X_train.columns]
        if len(missing) > 0:
            raise ValueError("Client " + subfolder + " misses features: " + ", ".join(missing))
        X_train = X_train[feature_names].to_numpy(dtype=np.float32)
        X_val = X_val[feature_names].to_numpy(dtype=np.float32)
        print("Client " + subfolder + " | train (tot,ben,ddos):(" + str(len(Y_train)) + "," + str(int((Y_train == 0).sum())) + "," + str(int((Y_train == 1).sum())) +
              ") | val (tot,ben,ddos):(" + str(len(Y_val)) + "," + str(int((Y_val == 0).sum())) + "," + str(int((Y_val == 1).sum())) + ")")
        raw_clients.append([subfolder, X_train, Y_train, X_val, Y_val])

    if len(raw_clients) == 0:
        return [], None, None, None

    mins = np.min([c[1].min(axis=0) for c in raw_clients], axis=0)
    maxs = np.max([c[1].max(axis=0) for c in raw_clients], axis=0)

    for c in raw_clients:
        c[1], c[2] = shuffle(normalize_csv_features(c[1], mins, maxs), c[2], random_state=seed)
        c[3], c[4] = shuffle(normalize_csv_features(c[3], mins, maxs), c[4], random_state=seed)

    return raw_clients, feature_names, mins, maxs

# min-max normalisation and reshape to (samples, 1, n_features, 1)
def normalize_csv_features(X, mins, maxs):
    rng = np.where((maxs - mins) > 0, maxs - mins, 1)
    X = np.clip((X - mins) / rng, 0, 1).astype(np.float32)
    return np.reshape(X, (X.shape[0], 1, X.shape[1], 1))

def scale_linear_bycolumn(rawpoints, mins,maxs,high=1.0, low=0.0):
    rng = maxs - mins
    return high - (((high - low) * (maxs - rawpoints)) / rng)