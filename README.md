# FLAD: Adaptive Federated Learning for DDoS Attack Detection

FLAD (a Federated Learning approach to DDoS Attack Detection) is an adaptive Federated Learning (FL) approach for training feed-forward neural networks, that implements a mechanism to monitor the classiﬁcation accuracy of the global model on the clients’ validations sets, without requiring any exchange of data. Thanks to this mechanism, FLAD can estimate the performance of the aggregated model and dynamically tune the FL process by assigning more computation to those clients whose attacks proﬁles are harder to learn.

More details on the architecture of FLAD and its performance in terms of detection accuracy and execution time are available in the following research paper:

Roberto Doriguzzi-Corin, Domenico Siracusa, "FLAD: Adaptive Federated Learning for DDoS attack detection", in Computers & Security,
Volume 137, 2024, doi: 10.1016/j.cose.2023.103597

The code with all the experiments presented in the paper is available in branch [*flad-paper-evaluation*](https://github.com/doriguzzi/flad-federated-learning-ddos/tree/flad-paper-evaluation).


## Installation

### Environment used for the reproduction (CSV pipeline)

All the results in ```results/``` and ```RESULTS.md``` were produced on Windows 11, CPU only, with Python 3.12.10 and the exact package versions in ```requirements.txt``` (TensorFlow 2.16.1, Keras 3.15.1, NumPy 1.26.4, pandas 3.0.6, scikit-learn 1.9.1, matplotlib 3.11.2):

```
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then run every command below with ```.\.venv\Scripts\python.exe``` instead of ```python```. The original installation instructions of the authors (conda, ```pcap``` pre-processing) follow.

### Original installation instructions

The current FLAD's Framework is implemented in Python v3.X (with X>=9) and tested with Keras and Tensorflow 2.16.1. It inherits the traffic pre-processing tool from the LUCID project (https://github.com/doriguzzi/lucid-ddos), implemented in Python v3.9 with the support of Numpy and Pyshark libraries. 

FLAD requires the installation of a number of Python tools and libraries. This can be done by using the ```conda``` software environment (https://docs.conda.io/projects/conda/en/latest/).
We suggest the installation of ```miniconda```, a light version of ```conda```. ```miniconda``` is available for MS Windows, MacOSX and Linux and can be installed by following the guidelines available at https://docs.conda.io/en/latest/miniconda.html#. 

Execute one of the following commands (based on your operating system) and follow the on-screen instructions:

```
bash Miniconda3-latest-Linux-x86_64.sh (on Linux operating systems)
bash Miniconda3-latest-MacOSX-arm64.sh (on Apple Silicon Mac)
```

Then create a new ```conda``` environment (called ```python312```) based on Python 3.12:

```
conda create -n python312 python=3.12
```

Activate the new ```python312``` environment:

```
conda activate python312
```

And configure the environment with ```tensorflow``` and a few more packages:

```
(python312)$ pip install tensorflow==2.16.1
(python312)$ pip install scikit-learn h5py pyshark
```

Pyshark is used in the ```lucid_dataset_parser.py``` script for data pre-processing.
Pyshark is just Python wrapper for tshark, meaning that ```tshark``` must be also installed. On an Ubuntu-based OS, use the following command:

```
sudo apt install tshark
```

Please note that the current parser code works with ```tshark``` **version 3.2.3 or lower** or **version 3.6 or higher**. Issues have been reported when using intermediate releases such as 3.4.X.

For the sake of simplicity, we omit the command prompt ```(python312)$``` in the following example commands in this README.   ```(python312)$``` indicates that we are working inside the ```python312``` execution environment, which provides all the required libraries and tools. If the command prompt is not visible, re-activate the environment as explained above.

## Traffic pre-processing

FLAD has been tested with a Multi Layer Perceptron (MLP) model consisting of two fully connected hidden layers of 32 neurons each. The output layer includes a single neuron whose value represents the predicted probability of a traffic flow of being malicious (DDoS). The input is an array-like representation of a traffic flow, the same as implemented in LUCID. For this reason, FLAD adopts the same traffic preprocessing tool of LUCID, including support to the CIC-DDoS2019 DDoS dataset from the University of New Brunswick (UNB) (https://www.unb.ca/cic/datasets/index.html). Follows the same procedure for traffic pre-processing presented in the LUCID repository (https://github.com/doriguzzi/lucid-ddos).

FLAD requires a labelled dataset, including the traffic traces in the format of ```pcap``` files. The traffic pre-processing functions are implemented in the ```lucid_dataset_parser.py``` Python script. It currently supports three DDoS datasets from the University of New Brunswick (UNB) (https://www.unb.ca/cic/datasets/index.html): CIC-IDS2017, CSE-CIC-IDS2018, CIC-DDoS2019, plus a custom dataset containing a SYN Flood DDoS attack (SYN2020). FLAD has been tested on the CIC-DDoS2019 dataset and the results are reported in the paper referenced above. More information on this traffic pre-processing tool can be found in the LUCID documentation.


### First step

The traffic pre-processing operation comprises two steps. The first parses the file with the labels (if needed) all extracts the features from the packets of all the ```pcap``` files contained in the source directory. The features are grouped into flows, where a flow is a set of features from packets with the same source IP, source UDP/TCP port, destination IP and destination UDP/TCP port and protocol. Flows are bi-directional, therefore, packet (srcIP,srcPort,dstIP,dstPort,proto) belongs to the same flow of (dstIP,dstPort,srcIP,srcPort,proto). The result is a set of intermediate binary files with extension ```.data```.

This first step can be executed with the following command:

```
python3 lucid_dataset_parser.py --dataset_type DOS2019 --dataset_folder /path_to/dataset_folder/ --packets_per_flow 10 --dataset_id DOS2019 --traffic_type all --time_window 10
```

This will process in parallel the two files, producing a file named ```10t-10n-DOS2019-preprocess.data```. In general, the script loads all the ```pcap``` files contained in the folder indicated with option ```--dataset_folder``` and starting with prefix ```dataset-chunk-```. The files are processed in parallel to minimise the execution time.

Prefix ```10t-10n``` means that the pre-processing has been done using a time window of 10 seconds (10t) and a flow length of 10 packets (10n). Please note that ```DOS2019``` in the filename is the result of option ```--dataset_id DOS2019``` in the command.

Time window and flow length are two hyperparameters of FLAD and LUCID. For more information, please refer to the research paper mentioned above or the original LUCID paper (10.1109/TNSM.2020.2971776). 

### Second step

The second step loads the ```*.data``` files, merges them into a single data structure stored in RAM memory, balances the dataset so that number of benign and DDoS samples are approximately the same, splits the data structure into training, validation and test sets, normalises the features between 0 and 1 and executes the padding of samples with zeros so that they all have the same shape.

Finally, three files (training, validation and test sets) are saved in *hierarchical data format* ```hdf5``` . 

The second step is executed with the command:

```
python3 lucid_dataset_parser.py --preprocess_folder /path_to/dataset_folder/
```

If the option ```--output_folder``` is not used, the output will be produced in the input folder specified with option ```--preprocess_folder```.

At the end of this operation, the script prints a summary of the pre-processed dataset. In our case, with these tiny traffic traces, the result should be something like the following:
```
2022-02-18 07:05:54 | examples (tot,ben,ddos):(402,202,200) | Train/Val/Test sizes: (321,37,44) | Packets (train,val,test):(2201,252,310) | options:--preprocess_folder /path_to/dataset_folder/00-WebDDoS/ |
```
This means 402 samples in total (202 benign and 200 DDoS), 321 in the training set, 37 in the validation set and 44 in the test set. The output also shows the total number of packets in the dataset divided in training, validation and test sets and the options used with the script. 

All the output of the ```lucid_dataset_parser.py``` script is saved within the output folder in the ```history.log``` file.

## CSV datasets

As an alternative to the ```pcap```-based pre-processing above, FLAD can be trained directly on CSV files of flow records (one row per flow, one column per feature, plus a label column), such as the CICFlowMeter CSV files distributed with CIC-IDS2017 and CIC-DDoS2019. No ```pcap``` files, ```tshark``` or ```pyshark``` are needed.

Organise the data in one subfolder per client and put the client's CSV files in it:

```
my_clients/
    00-DNS/DrDoS_DNS.csv
    01-LDAP/DrDoS_LDAP.csv
    02-Portmap/portmap-train.csv
    02-Portmap/portmap-val.csv
```

- If a client folder contains ```*-train.csv``` and ```*-val.csv``` files, they are used as they are.
- Otherwise all the CSV files in the folder (except ```*-test.csv```) are merged and split into training (90%) and validation (10%) sets.
- The label column is auto-detected (```Label```, ```Class```, ...) or set with ```--label_column```. Values ```BENIGN```, ```Normal``` or ```0``` are benign traffic, any other value is DDoS.
- Flow identifiers (Flow ID, IP addresses, source port, timestamp) and non-numeric columns are discarded. The remaining features are normalised between 0 and 1 with min/max values shared by all the clients, which are saved in ```csv-features-scaler.npz``` in the output folder along with the feature names.
- Use ```--max_rows``` to limit the number of rows loaded from each CSV file (the CIC-DDoS2019 CSV files are very large).

```
python3 flad_main.py --clients ./my_clients/ --max_rows 200000
```

### Downloading the CIC-DDoS2019 CSV files

The CSV files are distributed by the Canadian Institute for Cybersecurity (University of New Brunswick) at https://www.unb.ca/cic/datasets/ddos-2019.html (a short form must be filled in to get the download link). Download the two CSV archives, one per day of capture, and unzip them into one folder, so that it contains ```CSV-01-12``` (12 January 2019, the "training day") and ```CSV-03-11``` (11 March 2019, the "testing day"). The data folders built from them (```csv_clients```, ```csv_clients_dedup```) are not in the repository because of their size; ```make_csv_clients.ps1``` rebuilds them.

### Preparing balanced clients from the CIC-DDoS2019 CSV files

The original CIC-DDoS2019 CSV files are very large (several GB each) and highly unbalanced (more than 97% attack rows). The script ```prepare_csv_clients.py``` builds one client folder per attack file, in the format expected by ```flad_main.py```:

- it reads each file in chunks and draws a uniform random sample of benign and attack rows from the whole file (option ```--max_rows``` of ```flad_main.py``` only reads the first rows);
- it balances each client to 50% benign / 50% attack, as in the FLAD paper;
- it splits each client into ```-train.csv``` (81%), ```-val.csv``` (9%) and ```-test.csv``` (10%), stratified by class, as in the paper (10% test, then 10% of the remaining data for validation);
- with ```--test_client NAME=FILE```, the test set of a client is taken from another file (e.g. the other day of the dataset) instead of a random split;
- with ```--attack_label NAME=LABEL```, only the attack rows with that label are kept for client ```NAME```. This is needed because several CSV files contain more than one attack (e.g. the day-1 ```UDPLag.csv``` also contains the WebDDoS rows, the day-2 ```LDAP.csv``` contains NetBIOS rows).

Rows are saved unchanged: the cleaning and the 0-1 normalisation are done by ```flad_main.py```. A summary of every client (rows in the source file, train/val/test sizes) is saved in ```prepare-summary.csv```, and the exact command in ```prepare-command.txt```.

```
python3 prepare_csv_clients.py -o ./csv_clients/ -S 0 \
    --client Portmap=/path_to/CSV-03-11/03-11/Portmap.csv \
    --client LDAP=/path_to/CSV-01-12/01-12/DrDoS_LDAP.csv \
    --test_client LDAP=/path_to/CSV-03-11/03-11/LDAP.csv
python3 flad_main.py --clients ./csv_clients/
```

#### The 13 clients of the paper

The PowerShell script ```make_csv_clients.ps1``` builds the 13 clients of the paper (Table 3), one attack per client, in the paper's order:

```
.\make_csv_clients.ps1 -DataRoot "C:\path_to\folder_with_CSV-01-12_and_CSV-03-11" -Output csv_clients -Seed 0
```

Choices made (not specified by the paper, which used ```pcap``` files and LUCID's pre-processing):

- All the attacks come from the first day (```CSV-01-12```), except Portmap (only recorded on the second day), UDPLag (second day, so that it does not share benign rows with WebDDoS, which is in the same day-1 file) and Syn (second day, which has 35,790 benign rows against 392 on the first day).
- Each client keeps all the benign rows of its file and the same number of randomly sampled attack rows. The paper's doubling of client sizes (402 to 1,638,404 samples) cannot be reproduced, because the number of benign rows per file limits the client size; client sizes range from about 880 (WebDDoS) to about 71,000 (Syn).

- With ```-Dedup```, rows with identical features (identifier columns ignored) are removed within each class before balancing and splitting, starting from the same random sample (same seed), so that no test row is a copy of a training row. Output folder: e.g. ```csv_clients_dedup```.

## Reproduction experiments

All the results of the experiments below are collected in [RESULTS.md](RESULTS.md) (generated by ```make_results_report.py```).

```run_experiments.py``` trains every configuration with every seed, scores each final model on the clients' test sets and averages the results over the seeds:

| Configuration | Meaning |
|---|---|
| ```flad``` | FLAD: clients with validation F1 at or below the average train in the next round, with adaptive epochs (1-5) and steps (10-1000) |
| ```fedavg_e1``` | FedAvg: a random 80% of the clients train in each round, 1 local epoch, batch size 50 |
| ```fedavg_e5``` | FedAvg: as above, 5 local epochs |

FLAD stops when the average validation F1 has not improved for 25 rounds; as in the paper (Section 8.1.1), FedAvg is then trained for the same number of rounds as the FLAD run with the same seed (```--no_match_rounds``` lets FedAvg use the patience rule instead). Seeds 0, 1 and 2 are used by default; the results in ```results/``` use seeds 0 to 4.

```
python run_experiments.py -c csv_clients -t csv_dup --seeds 0 1 2 3 4
python run_experiments.py -c csv_clients_dedup -t csv_dedup --seeds 0 1 2 3 4
```

Results are saved in ```results/<tag>/```: one folder per run (model, ```train.log```, ```federated-tuning.csv```, ```test-results.csv```), ```all_runs.csv```, ```summary.csv``` (mean and standard deviation over the seeds) and ```per_client_tpr.csv``` (TPR on each client's test set, as in the paper's Table 6). Runs that already have a model are skipped, so the script can be restarted.

The test sets are used only by ```flad_evaluate.py```, which can also be run on its own:

```
python flad_evaluate.py -c csv_clients -r results/csv_dup
```

It reports, per client, on average over the clients and on all the test samples pooled: F1, precision, recall (TPR), false positive rate (FPR) and accuracy, plus the number of rounds and the training time of the run.

New ```flad_main.py``` options: ```-t/--mode flad|fedavg```, ```-b/--batch_size``` (fixed local batch size) and ```-D/--drop_features``` (comma-separated CSV features to leave out).

```compare_with_paper.py -t csv_dup``` puts the results next to the paper's Tables 5 and 6 (```paper_table5.csv```, ```paper_table6.csv```).

### Pitfall tests

Each pitfall test is a separate script or flag, off by default, so the reproduction pipeline above is never changed by a test:

| Pitfall | How it is run | Output |
|---|---|---|
| P4 spurious correlations | ```baselines.py --feature_check``` (single-feature check), then ```-D "Destination Port,Inbound"``` on ```run_experiments.py``` and ```baselines.py``` (retraining without the two features) | ```results/csv_dup_pitfalls/baselines/feature_check.csv```, ```results/csv_dup_drop/```, ```results/csv_dup_pitfalls/baselines_drop/``` |
| P6 inappropriate baseline | ```baselines.py``` | ```results/csv_dup_pitfalls/baselines/``` |
| P7 inappropriate performance measures | MCC per attack, computed by ```make_results_report.py``` from the confusion counts in each ```test-results.csv``` | RESULTS.md, section 9 |
| P8 base rate fallacy | ```base_rate.py``` | ```results/csv_dup_pitfalls/base_rate*.csv``` |

| Script | Test |
|---|---|
| ```baselines.py``` | Simple baselines on the same data, features and test sets: logistic regression and random forest trained on all the clients' data pooled (```central_lr```, ```central_rf```), and a random forest per client trained on its own data only (```local_rf```) |
| ```baselines.py --feature_check``` | For each feature on its own, the best single threshold (learned on the training sets, scored on the test sets), plus the random forest's feature importances (```feature_check.csv```) |
| ```run_experiments.py -D "..."``` | FLAD and FedAvg retrained without the given features |
| ```base_rate.py``` | Precision and F1 of already trained models when attacks are 50%, 10%, 1% or 0.1% of the traffic (computed from TPR and FPR, and checked by re-sampling the pooled test sets) |

```
python baselines.py -c csv_clients -o results/csv_dup_pitfalls/baselines
python baselines.py -c csv_clients -o results/csv_dup_pitfalls/baselines --feature_check
python baselines.py -c csv_clients -o results/csv_dup_pitfalls/baselines_drop -D "Destination Port,Inbound"
python run_experiments.py -c csv_clients -t csv_dup_drop -D "Destination Port,Inbound" --seeds 0 1 2 3 4
python base_rate.py -c csv_clients -r results/csv_dup results/csv_dup_pitfalls/baselines -o results/csv_dup_pitfalls/base_rate.csv
python base_rate.py -c csv_clients -r results/csv_dup_drop results/csv_dup_pitfalls/baselines_drop -o results/csv_dup_pitfalls/base_rate_drop.csv
```

### Figures and tables

Every table and figure is regenerated from the result files (no number is typed by hand):

```
python compare_with_paper.py -t csv_dup        (and -t csv_dedup, -t csv_dup_drop): paper Tables 5 and 6 vs ours
python make_figures.py                         figures/: paper Fig. 4 equivalent (F1 per round on WebDDoS and Syn),
                                               P8 precision vs attack share, P4 before/after
python make_results_report.py                  RESULTS.md: every table, with mean and std over the seeds
python report/make_full_report.py              report/FLAD_full_results.md and .pdf (PDF printed by Microsoft Edge)
```

### Extension: dishonest client

The dishonest-client experiment (a client that always reports F1 = 0 to manipulate FLAD's client selection, and two server-side defenses) is kept apart from the reproduction, in branch ```feature/dishonest-clients```: see ```run_attack.py``` and ```ATTACK_RESULTS.md``` there.

## Evaluation

FLAD's main script is ```flad_main.py```. The script implements a range of tests to train an NN model (either a Multi-Layer Perceptron (MLP) or a Convolutional Neural Network (CNN)) under federated learning settings.

### The training process

The federated training process can be started by executing the following command:

```
python3 flad_main.py --clients /path_to/client_folders/ 
```

where option ```--clients``` (or ```-c```) is used to indicate the folder that contains the clients' local datasets. The folder must be organised in subfolders, one for each client, containing the local training and validation sets in ```.hdf5``` format. The ```sample_clients``` folder contains four sample clients, each with a local dataset comprising benign and attack traffic (one attack type per client). It can be used to quickly test FLAD in a simple scenario by running:

```
python3 flad_main.py --clients ./sample_clients/
```

By default, the script executes the FL procedure using all the FLAD algorithms, including the adaptive selection and tuning of the clients. While the automated mechanism for the selection of clients cannot be disabled, you have the flexibility to specify a fixed number of local epochs and steps/epoch for each client in every round by using one of the following command-line listed below: 

- ```-c```, ```--clients```: folder with the clients local datasets.
- ```-o```, ```--output_folder```: folder where FLAD saves the final global model and the federated training log files (default: ```./log```). If the folder does not exist, it will be automatically created.
- ```-e```, ```--local_epochs```: number of local training epochs performed by clients at every round of federated training (default: ```None```, which means adaptive).
- ```-s```, ```--steps_per_epoch```: number of local MBGD steps/epoch performed by clients at every round of federated training (default: ```None```, which means adaptive).
- ```-m```, ```--model```: Load a model from disk (path to a ```hd5``` file) or use a predefined NN architecture (```mlp``` (default) and ```cnn``` are possible options).
- ```-O```, ```--optimizer```: Optimizer used by clients to train the global model (options are SGD and Adam).
- ```-r```, ```--rounds```: Number of rounds of federated training. When set, the *patience*-based mechanism is disabled and the training process stops after the specified number of rounds.
- ```-S```, ```--rn_seed```: Seed for the pseudo-number generators of various libraries used in the code, such as: Tensorflow, Numpy, Scikit-learn, etc.).

The final global model and the log of the training process are saved in ```h5``` and ```csv``` format respectively in the folder specified with the option ```--output_folder```, or within a subfolder of folder ```./log```, if ```--output_folder``` is not used.


## Acknowledgements

If you are using FLAD's code for scientific research, please cite the related paper in your manuscript as follows:

Roberto Doriguzzi-Corin, Domenico Siracusa, "FLAD: Adaptive Federated Learning for DDoS attack detection", in Computers & Security,
Volume 137, 2024, doi: 10.1016/j.cose.2023.103597

This work has been partially supported by the European Union's Horizon Europe Programme under grant agreement No 101070473 (project FLUIDOS). 

### Credits for this reproduction

- **Code.** This repository is a fork of the authors' code, https://github.com/doriguzzi/flad-federated-learning-ddos (Roberto Doriguzzi-Corin, Domenico Siracusa; Apache License 2.0). The FLAD training loop, the models and the ```pcap``` pipeline are theirs. Added for the reproduction: CSV support, FedAvg mode, evaluation on test sets, experiment runner, comparison with the paper, pitfall tests, figures and reports.
- **Dataset.** CIC-DDoS2019, Canadian Institute for Cybersecurity, University of New Brunswick: I. Sharafaldin, A. H. Lashkari, S. Hakak, A. A. Ghorbani, "Developing Realistic Distributed Denial of Service (DDoS) Attack Dataset and Taxonomy", IEEE 53rd International Carnahan Conference on Security Technology (ICCST), 2019. https://www.unb.ca/cic/datasets/ddos-2019.html
- **Pitfalls.** D. Arp et al., "Dos and Don'ts of Machine Learning in Computer Security", USENIX Security 2022.
- **Libraries.** TensorFlow/Keras, NumPy, pandas, scikit-learn, SciPy, h5py, matplotlib (versions in ```requirements.txt```).

## Collaborations
FLAD is also available as a baseline implementation for [Flower](https://github.com/flwrlabs/flower/tree/main), an open-source framework for building federated AI systems.


## License

The code is released under the Apache License, Version 2.0.

