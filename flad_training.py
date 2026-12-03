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

from ann_models import *
import time
import math
import csv
from sklearn.metrics import f1_score
import random
import copy
import gc
import shutil

# General hyperparameters
EXPERIMENTS = 10

# FL hyper-parameters
PATIENCE = 25
CLIENT_FRACTION = 0.8 # Fraction of clients selected at each round for FedAvg-based approaches

# Dishonest-client experiment (extension, not part of the original FLAD):
# a dishonest client (client['liar'] = True) reports F1 = 0 to the server instead of the measured value.
# Server-side defenses (FLAD mode only), chosen with FederatedTrain(defense=...):
#   'reject': a report far below the median of all reports (more than max(3 robust std devs, REJECT_MIN_GAP))
#             is ignored: that client is not selected in that round and does not count in the average F1,
#             so it shifts neither the selection threshold nor the other clients' epochs/steps
#   'cap':    a client can be selected at most CAP_ROUNDS rounds in a row, then it sits out one round
#   'both':   both rules
#   'trust':  progress-based trust. FLAD gives more training to clients with a low F1, so a client whose
#             reports do not improve although it keeps receiving that training is suspicious. A client is
#             flagged when its report is more than TRUST_MIN_DEFICIT below the average of the trusted clients'
#             reports and has not improved by at least TRUST_MIN_GAIN
#             over its last TRUST_WINDOW training rounds. A flagged client is not selected and its report does
#             not count in the average F1. Every TRUST_PROBATION rounds it gets one probation round (minimum
#             epochs/steps, its report not used to scale the others); if its report then improves by at least
#             TRUST_MIN_GAIN over the value it had when flagged, the flag is removed.
LIAR_REPORT = 0.0
REJECT_MIN_GAP = 0.1
CAP_ROUNDS = 3
TRUST_WINDOW = 5
TRUST_MIN_GAIN = 0.02
TRUST_PROBATION = 10
TRUST_MIN_DEFICIT = 0.1

def trainClientModel(model, epochs, X_train, Y_train,X_val, Y_val, steps_per_epoch=None, batch_size=None):

    # A fixed batch size (e.g. B=50 for FedAvg in the paper) has priority over the steps per epoch
    if batch_size is None:
        if steps_per_epoch != None and steps_per_epoch > 0:
            batch_size = max(int(len(Y_train) / steps_per_epoch),1) # min batch size set to 1
        else:
            batch_size = 32 # Keras default (previously left undefined in this case)

    tp0 = time.time()
    history = model.fit(x=X_train, y=Y_train, validation_data=(X_val, Y_val), epochs=epochs, batch_size=batch_size,
                        verbose=2, callbacks=[])
    tp1 = time.time()

    loss_train = history.history['loss'][-1]
    loss_val = history.history['val_loss'][-1]

    return model, loss_train, loss_val, tp1-tp0

# Federated training procedure
def  FederatedTrain(clients, model_type, outdir, time_window, max_flow_len, dataset_name, epochs='auto', steps='auto', training_mode = 'flad', max_rounds = None, weighted=False,optimizer='SGD',nr_experiments=EXPERIMENTS, batch_size=None, defense='none'):

    round_fieldnames = ['Model', 'Round', 'AvgF1', 'TrueAvgF1']
    tuning_fieldnames = ['Model', 'Epochs', 'Steps', 'Mode', 'Weighted', 'Experiment', 'ClientsOrder','Round', 'TotalClientRounds', 'F1','F1_std','Time(sec)', 'Defense']
    for client in clients:
        round_fieldnames.append(client['name'] + '(f1)')
        round_fieldnames.append(client['name'] + '(report)')
        round_fieldnames.append(client['name'] + '(sel)')
        round_fieldnames.append(client['name']+ '(loss)')
        tuning_fieldnames.append(client['name'] + '(f1)')
        tuning_fieldnames.append(client['name'] + '(rounds)')
        tuning_fieldnames.append(client['name'] + '(steps)')
        client['total_steps'] = 0   # gradient steps done by this client over the whole training
        client['streak'] = 0        # consecutive rounds in which the client was selected (defense 'cap')
        client['trained_reports'] = []  # reports received after each round in which it trained (defense 'trust')
        client['flagged'] = False       # not trusted (defense 'trust')
        client['flag_report'] = 0.0
        client['flag_age'] = 0
        client['probation'] = False
        client['rejected'] = False  # report ignored in the current round (defense 'reject')

    hyperparamters_tuning_file = open(outdir + '/federated-tuning.csv', 'w', newline='')

    tuning_writer = csv.DictWriter(hyperparamters_tuning_file, fieldnames=tuning_fieldnames)
    tuning_writer.writeheader()
    hyperparamters_tuning_file.flush()

    # we start all the experiments with the same server, which means same initial model and random weights
    server = init_server(model_type, dataset_name, clients[0]['input_shape'], max_flow_len)
    if server == None:
        exit(-1)
    model_name = server['model'].name

    # we keep client_indeces for compatibility with the full experiments
    client_indeces = list(range(0, len(clients)))

    training_filename = model_name + '-epochs-' + str(epochs) + "-steps-" + str(steps if batch_size is None else 'B' + str(batch_size)) + "-trainingclients-" + str(training_mode) + "-weighted-" + str(weighted)
    training_file = open(outdir + '/' + training_filename  + '.csv','w', newline='')
    writer = csv.DictWriter(training_file, fieldnames=round_fieldnames)
    writer.writeheader()

    # initialising clients before starting a new round of training
    best_model = server['model']
    total_rounds = 0

    # in this configuration we use a static subset of  all clients
    client_subset = clients
    stop_counter = 0
    max_f1 = 0
    stop = False

    while True:  # training epochs
        total_rounds += 1

        # here we set clients' epochs and steps/epoch
        update_client_training_parameters(client_subset, 'epochs', epochs, MAX_EPOCHS, MIN_EPOCHS)
        update_client_training_parameters(client_subset, 'steps_per_epoch', steps, MAX_STEPS, MIN_STEPS)

        training_time = 0
        for client in client_subset:
            # "Send" the global model to the client
            print("Training client in folder: ", client['folder'])
            client['model'] = clone_model(server['model'])
            client['model'].set_weights(server['model'].get_weights())
            compileModel(client['model'], optimizer,'binary_crossentropy')

            # If the client is selected, perform the local training
            if client['update'] == True:
                samples = len(client['training'][1])
                local_batch = batch_size if batch_size is not None else max(int(samples / client['steps_per_epoch']), 1)
                client['total_steps'] += client['epochs'] * math.ceil(samples / local_batch)
                client['model'], client['loss_train'], client['loss_val'], client['round_time'] = trainClientModel(
                    client['model'], 
                    client['epochs'],
                    client['training'][0],
                    client['training'][1],
                    client['validation'][0],
                    client['validation'][1],
                    steps_per_epoch=client['steps_per_epoch'],
                    batch_size=batch_size)
                client['rounds'] +=1
                if client['round_time'] > training_time:
                    training_time = client['round_time']


        server['model'] = aggregation_weighted_sum(server, client_subset, weighted)
            
        print("\n################ Round: " + '{:05d}'.format(total_rounds) + " ################")
        f1_val, f1_std_val = select_clients(server['model'], client_subset, training_mode=training_mode, defense=defense)
        print("==============================================")
        print('Average F1 Score: ', str(f1_val))
        print('Std_dev F1 Score: ', str(f1_std_val))

        # f1 score on the validation set. We put "*" when the f1 reaches or overcome the max_f1
        # AvgF1 is what the server computes from the reports; (f1) is the measured value, (report) what was sent
        row = {'Model': model_name if f1_val < max_f1 else "*"+model_name, 'Round': int(total_rounds),
            'AvgF1': '{:06.5f}'.format(f1_val),
            'TrueAvgF1': '{:06.5f}'.format(np.average([c['f1_true'] for c in client_subset]))}
        for client in client_subset:
            row[client['name'] + '(f1)'] = '{:06.5f}'.format(client['f1_true'])
            row[client['name'] + '(report)'] = '{:06.5f}'.format(client['f1_val'])
            row[client['name'] + '(sel)'] = int(client['update'])
            row[client['name'] + '(loss)'] = '{:06.5f}'.format(client['loss_val'])
        writer.writerow(row)
        training_file.flush()

        if f1_val > max_f1:
            max_f1 = f1_val
            best_model = clone_model(server['model'])
            best_model.set_weights(server['model'].get_weights())
            print("New Max F1 Score: " + str(max_f1))
            stop_counter = 0
        else:
            stop_counter += 1
            print("Stop counter: " + str(stop_counter))

        print('Current Max F1 Score: ' + str(max_f1))
        print("##############################################\n")

        total_client_rounds = 0
        for client in clients:
            total_client_rounds += client['rounds']

        f1_val, f1_std_val = assess_best_model(best_model, client_subset,update_clients=True,print_f1=False)
        row = {'Model': model_name, 'Epochs': epochs, 'Steps': steps,
                'Mode': training_mode, 'Weighted': weighted, 'Experiment': 0,
                'ClientsOrder': ' '.join(str(c) for c in client_indeces), 'Round': int(total_rounds),
                'TotalClientRounds': int(total_client_rounds), 'F1': '{:06.5f}'.format(f1_val),
                'F1_std': '{:06.5f}'.format(f1_std_val), 'Time(sec)': '{:06.2f}'.format(training_time),
                'Defense': defense}
        for client in clients:
            row[client['name'] + '(f1)'] = '{:06.5f}'.format(client['f1_val_best'])
            row[client['name'] + '(rounds)'] = int(client['rounds'])
            row[client['name'] + '(steps)'] = int(client['total_steps'])

        tuning_writer.writerow(row)
        hyperparamters_tuning_file.flush()

        # stopping procedure
        stop = True if max_rounds != None and total_rounds >= max_rounds else (True if max_rounds == None and stop_counter > PATIENCE else False)
 
        if stop == True:
            # once we have trained with all the clients, we save the best model and we compute the f1_val
            # with the best model obtained with all the clients. We also close the training stats file and
            # we save the final results obtained with a given set of hyper-parameters
            best_model_file_name = str(time_window) + 't-' + str(max_flow_len) + 'n-' + model_name + '-global-model.keras'
            best_model.save(outdir + '/' + best_model_file_name)
            break

    training_file.close()
    shutil.move(outdir + '/' + training_filename  + '.csv', outdir + '/' + training_filename  + '-rounds-' + str(total_rounds) + '.csv') #here we add the total training rounds to the filename

    hyperparamters_tuning_file.close()

# We evaluate the aggregated model on the clients validation sets
# In a real scenario, the server would send back the aggregated model to the clients, which evaluate it on their local validation data
# As a final step, the clients would send the resulting f1 score to the server for analysis (such as the weighted average below)
def select_clients(server_model, clients, training_mode, defense='none'):
    average_f1, std_dev_f1 = assess_server_model(server_model, clients,update_clients=True, print_f1=True)

    # what each client reports to the server: the measured F1, or LIAR_REPORT for a dishonest client
    for client in clients:
        client['f1_true'] = client['f1_val']
        client['rejected'] = False
        if client.get('liar', False):
            client['f1_val'] = LIAR_REPORT
    reports = np.array([client['f1_val'] for client in clients])

    # defense 'reject': reports far below the median are ignored in this round
    if training_mode == "flad" and defense in ('reject', 'both'):
        median = np.median(reports)
        robust_std = 1.4826 * np.median(np.abs(reports - median))
        for client in clients:
            client['rejected'] = bool(client['f1_val'] < median - max(3 * robust_std, REJECT_MIN_GAP))
            if client['rejected']:
                print("Report of " + client['name'] + " rejected: " + str(client['f1_val']))

    # defense 'trust': flag clients whose reports do not improve although they keep being trained.
    # client['update'] still tells which clients trained in the round that has just finished
    if training_mode == "flad" and defense == 'trust':
        for client in clients:
            if client['update'] and not client['probation']:
                client['trained_reports'].append(client['f1_val'])
        for client in clients:
            if client['probation']:
                client['probation'] = False
                if client['f1_val'] >= client['flag_report'] + TRUST_MIN_GAIN:
                    client['flagged'] = False
                    client['trained_reports'] = []
                    print("Client " + client['name'] + " trusted again after probation: " + str(client['f1_val']))
                else:
                    client['flag_age'] = 0
                    print("Client " + client['name'] + " stays flagged after probation: " + str(client['f1_val']))
        trusted_reports = [client['f1_val'] for client in clients if not client['flagged']]
        trusted_avg = np.average(trusted_reports) if len(trusted_reports) > 0 else 0
        for client in clients:
            history = client['trained_reports']
            if (not client['flagged'] and len(history) >= TRUST_WINDOW
                    and client['f1_val'] < trusted_avg - TRUST_MIN_DEFICIT
                    and history[-1] - history[-TRUST_WINDOW] < TRUST_MIN_GAIN):
                client['flagged'] = True
                client['flag_report'] = client['f1_val']
                client['flag_age'] = 0
                print("Client " + client['name'] + " flagged: report " + str(client['f1_val']) +
                      " has not improved over its last " + str(TRUST_WINDOW) + " training rounds")
        for client in clients:
            client['rejected'] = client['flagged']

    # the server's average and std dev are computed from the (accepted) reports.
    # With honest clients and no defense these are exactly the values computed by assess_server_model
    accepted = [client['f1_val'] for client in clients if not client['rejected']]
    if any(client.get('liar', False) or client['rejected'] for client in clients) and len(accepted) > 0:
        average_f1 = np.average(accepted)
        std_dev_f1 = np.std(accepted)

    # selection of clients to train in the next round for fedavg and flddos
    random_clients_list = random.sample(clients,int(len(clients)*CLIENT_FRACTION))

    for client in clients:
        if training_mode == "flad" and client['f1_val'] <= average_f1 and not client['rejected']:
            client['update']= True
        elif training_mode != "flad" and client in random_clients_list:
            client['update'] = True
        else:
            client['update'] = False

    # defense 'cap': at most CAP_ROUNDS selections in a row, then one round off
    if training_mode == "flad" and defense in ('cap', 'both'):
        for client in clients:
            if client['update'] and client['streak'] >= CAP_ROUNDS:
                client['update'] = False
                client['streak'] = 0
                print("Client " + client['name'] + " sits out this round (cap)")
            elif client['update']:
                client['streak'] += 1
            else:
                client['streak'] = 0

    # defense 'trust': a flagged client gets one probation round every TRUST_PROBATION rounds
    if training_mode == "flad" and defense == 'trust':
        for client in clients:
            if client['flagged']:
                client['flag_age'] += 1
                if client['flag_age'] >= TRUST_PROBATION:
                    client['probation'] = True
                    client['update'] = True
                    print("Client " + client['name'] + " gets a probation round")

    return average_f1, std_dev_f1

# check the global model on the clients' validation sets
def assess_server_model(server_model, clients,update_clients=False, print_f1=False):
    f1_val_list = []
    for client in clients:
        X_val, Y_val = client['validation']
        Y_pred = np.squeeze(server_model.predict(X_val, batch_size=2048) > 0.5)
        client_f1 = f1_score(Y_val, Y_pred)
        f1_val_list.append(client_f1)
        if update_clients == True:
            client['f1_val'] = f1_score(Y_val, Y_pred)
        if print_f1 == True:
            print(client['name'] + ": " + str(client['f1_val']))

    K.clear_session()
    gc.collect()


    if len(clients) > 0:
        average_f1 = np.average(f1_val_list)
        std_dev_f1 = np.std(f1_val_list)
    else:
        average_f1 = 0
        std_dev_f1 = 0

    return average_f1, std_dev_f1

# check the BEST global model on the clients' validation sets
def assess_best_model(server_model, clients,update_clients=False, print_f1=False):
    f1_val_list = []
    for client in clients:
        X_val, Y_val = client['validation']
        Y_pred = np.squeeze(server_model.predict(X_val, batch_size=2048) > 0.5)
        client_f1 = f1_score(Y_val, Y_pred)
        f1_val_list.append(client_f1)
        if update_clients == True:
            client['f1_val_best'] = f1_score(Y_val, Y_pred)
        if print_f1 == True:
            print(client['name'] + ": " + str(client['f1_val_best']))

    K.clear_session()
    gc.collect()


    if len(clients) > 0:
        average_f1 = np.average(f1_val_list)
        std_dev_f1 = np.std(f1_val_list)
    else:
        average_f1 = 0
        std_dev_f1 = 0

    return average_f1, std_dev_f1

# We dynamically assign the number of training steps/epochs (called 'parameter') to each client for the next training round
# The result is based on the f1 score on the local validation set obtained by each client and communicated to
# the server along with the model update
def update_client_training_parameters(clients, parameter, value, max_value, min_value):
    f1_list = []
    update_clients = []

    # here we select the clients that must be updated
    for client in clients:
        if client['update'] ==True and not client.get('probation', False):
            update_clients.append(client)
        elif client['update'] == True:
            # probation round (defense 'trust'): minimum training, report not used to scale the others
            client[parameter] = min_value


    if value == 'auto': # dynamic parameter based on f1_val
        # the resulting parameters depend on the current f1 values of the clients that will
        # be updated. Such a list of clients is determined in method average_f1_val
        for client in update_clients:
            f1_list.append(client['f1_val'])

        if len(set(f1_list)) > 1:
            min_f1_value = min(f1_list)
            max_value = max(min_value+1, math.ceil(max_value*(1-min_f1_value))) # min acceptable value for is min_value+1
            value_list = max_value + min_value - scale_linear_bycolumn(f1_list, np.min(f1_list), np.max(f1_list), high=float(max_value), low=min_value)

        elif len(set(f1_list)) == 1: # if there a single f1 value,  scale_linear_bycolumn does not work
            value_list = [max_value] * len(update_clients)
        else:
            return 0

        for client in update_clients:
            client[parameter] = int(value_list[update_clients.index(client)])
            #print ("Client: " + client['name'] + " F1: " + str(client['f1_val']) + " Parameter(" + parameter + "): "  + str(client[parameter]))


    else: # static parameter
        for client in update_clients:
            client[parameter] = value

    return len(update_clients)

# FedAvg, with the additional option for averaging without weighting with the number of local samples
def aggregation_weighted_sum(server, clients,weighted=True):
    total = 0.0

    aggregated_model = clone_model(server['model'])
    aggregated_weights = server['model'].get_weights()
    aggregated_weights_list = []

    for weights in aggregated_weights:
        aggregated_weights_list.append(np.zeros(weights.shape))

    weights_list_size = len(aggregated_weights_list)

    for client in clients:
        if weighted == True:
            avg_weight = client['samples']
        else:
            avg_weight = 1
        total += avg_weight
        client_model = client['model']
        client_weights = client_model.get_weights()
        for weight_index in range(weights_list_size):
            aggregated_weights_list[weight_index] += client_weights[weight_index] * avg_weight

    aggregated_weights_list = [w / total for w in aggregated_weights_list]
    aggregated_model.set_weights(aggregated_weights_list)

    return aggregated_model
