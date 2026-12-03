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

import sys
from flad_training import *
import argparse

def main(argv):
    help_string = 'Basic usage: python flad_main.py -c Dataset/DOS2019_highly_unbalanced -t flad'

    parser = argparse.ArgumentParser(
        description='FLAD, Adaptive Federated Learning for DDoS Attack Detection',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument('-c', '--clients', nargs='?', type=str,
                        help='Folder with the clients local datasets')

    parser.add_argument('-e', '--local_epochs', nargs='?', type=int, default=None,
                        help='Number of local epochs (default: None, which means adaptive)')

    parser.add_argument('-m', '--model', type=str, default="mlp", choices=['mlp', 'cnn'],
                        help='Load model from disk (when a path is passed) or generate a new model (mlp and cnn are possible options)')

    parser.add_argument('-o', '--output_folder', nargs='?', type=str, default=None,
                        help='Folder which stores the training/testing results (default: ./log ')

    parser.add_argument('-r', '--rounds', default=None, type=int,
                        help='Federated training iterations')
    
    parser.add_argument('-s', '--steps_per_epoch', nargs='?', type=int, default=None,
                        help='Steps of gradient descent taken at each epoch (default: None, which means adaptive)')

    parser.add_argument('-O', '--optimizer', type=str, default="SGD", choices=['SGD', 'Adam'],
                        help='Optimizer (SGD, Adam)')
    
    parser.add_argument('-S', '--rn_seed', nargs='?', type=int, default=0,
                        help='Seed value for RNGs used in FLAD')

    parser.add_argument('-t', '--mode', type=str, default='flad', choices=['flad', 'fedavg'],
                        help='flad: adaptive client selection (clients with F1 <= average F1 train in the next round). '
                             'fedavg: a random 80%% of the clients train in each round (use with -e and -b)')

    parser.add_argument('-b', '--batch_size', nargs='?', type=int, default=None,
                        help='Fixed local batch size, e.g. 50 for FedAvg as in the paper (default: None, '
                             'which means batch size = training samples / steps per epoch)')

    parser.add_argument('-l', '--label_column', nargs='?', type=str, default=None,
                        help='Name of the label column in the CSV files (default: None, which means auto-detect, e.g. "Label")')

    parser.add_argument('-n', '--max_rows', nargs='?', type=int, default=None,
                        help='Max number of rows loaded from each CSV file (default: None, which means all)')

    parser.add_argument('-D', '--drop_features', type=str, default=None,
                        help='CSV datasets: comma-separated features to leave out, e.g. "Destination Port,Protocol" '
                             '(default: None, which means all the features)')

    parser.add_argument('--liars', type=str, default=None,
                        help='Dishonest-client experiment: comma-separated clients (part of the folder name, e.g. "SSDP") '
                             'that always report F1 = 0 to the server (default: None, all clients honest)')

    parser.add_argument('--poison', action='store_true',
                        help='Dishonest-client experiment: the liars also train with their attack flows labelled as benign')

    parser.add_argument('--defense', type=str, default='none', choices=['none', 'reject', 'cap', 'both', 'trust'],
                        help='Dishonest-client experiment, FLAD mode: reject = ignore reports far below the median; '
                             'cap = at most 3 selections in a row; both = the two rules; trust = flag clients whose '
                             'reports do not improve although they keep being trained (default: none, original FLAD)')

    args = parser.parse_args()

    SEED = args.rn_seed
    # Seed Random Numbers
    tf.keras.utils.set_random_seed(SEED)
    os.environ['PYTHONHASHSEED']=str(SEED)
    np.random.seed(SEED)
    rn.seed(SEED)
    
    if args.output_folder == None:
        if os.path.isdir("./log") == False:
            os.mkdir("./log")
        output_folder = "./log" + "/federated_training-" + time.strftime("%Y%m%d-%H%M%S") + "/"
    else:
        output_folder = args.output_folder
        
    if os.path.isdir(output_folder) == False:
        os.mkdir(output_folder)

    # For the epochs, 0 has the same meaning than "None", i.e. "auto"
    epochs = 'auto'
    if args.local_epochs != None and args.local_epochs > 0:
        epochs = int(args.local_epochs)

    # For the steps, "None" means "auto", while 0 means computing the number of steps based on the batch_size
    steps = 'auto'
    if args.steps_per_epoch != None:
        steps = int(args.steps_per_epoch)

    if args.clients is not None:
        subfolders = glob.glob(args.clients + "/*/")
        subfolders.sort()

        # clients initialisation
        clients = []
        if any(has_csv_files(subfolder) for subfolder in subfolders):
            # CSV datasets: one row per flow, no time window and "flows" of one row
            time_window, max_flow_len, dataset_name = 0, 1, "CSV"
            csv_clients, feature_names, mins, maxs = load_csv_clients(subfolders, SEED, args.label_column, args.max_rows,
                                                                       args.drop_features.split(',') if args.drop_features else None)
            for subfolder, X_train, Y_train, X_val, Y_val in csv_clients:
                client = init_client(subfolder, X_train, Y_train, X_val, Y_val, dataset_name, time_window, max_flow_len)
                clients.append(client)
            if len(clients) > 0:
                # features and normalisation values needed to use the global model on new data
                np.savez(os.path.join(output_folder, "csv-features-scaler.npz"),
                         feature_names=np.array(feature_names), mins=mins, maxs=maxs)
        else:
            # pre-processed datasets in hdf5 format (LUCID's traffic pre-processing tool)
            for subfolder in subfolders:
                try:
                    X_train, Y_train, time_window, max_flow_len, dataset_name = load_set(subfolder, "train",SEED)
                    X_val, Y_val, time_window, max_flow_len, dataset_name = load_set(subfolder, "val",SEED)
                except Exception as e:
                    print("Skipping client " + subfolder + ": " + type(e).__name__ + ": " + str(e))
                    continue

                client = init_client(subfolder, X_train, Y_train, X_val, Y_val, dataset_name, time_window, max_flow_len)
                clients.append(client)

        if len(clients) == 0:
            print("No clients found!")
            exit(-1)

        # check clients consistency
        if check_clients(clients) == False:
            exit(-1)

        # dishonest clients (extension): mark the liars and, with --poison, relabel their attack flows as benign
        if args.liars:
            for name in args.liars.split(','):
                matches = [c for c in clients if name.strip().lower() in c['name'].lower()]
                if len(matches) != 1:
                    print("--liars: '" + name + "' matches " + str(len(matches)) + " clients")
                    exit(-1)
                liar = matches[0]
                liar['liar'] = True
                print("Dishonest client: " + liar['name'] + (" (poisoned labels)" if args.poison else ""))
                if args.poison:
                    X_train, Y_train = liar['training']
                    Y_poisoned = np.array(Y_train, copy=True)
                    print("  attack flows relabelled as benign: " + str(int(np.sum(Y_poisoned == 1))))
                    Y_poisoned[Y_poisoned == 1] = 0
                    liar['training'] = (X_train, Y_poisoned)
        elif args.poison:
            print("--poison needs --liars")
            exit(-1)

        # full FL training
        FederatedTrain(clients, args.model, output_folder, time_window, max_flow_len, dataset_name,
                        epochs=epochs, steps=steps, training_mode=args.mode, max_rounds = args.rounds, weighted=False,
                        optimizer=args.optimizer, nr_experiments=EXPERIMENTS, batch_size=args.batch_size,
                        defense=args.defense)

if __name__ == "__main__":
    main(sys.argv[1:])
