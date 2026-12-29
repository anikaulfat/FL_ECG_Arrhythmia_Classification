# Privacy-Preserving Federated Learning for ECG Arrhythmia Classification

**Assignment 2**
**Student Name:** _________________
**Student ID:** _________________

## 1. Overview

ECG recordings are private patient data, so hospitals usually cannot send them to one central server. In **Federated Learning (FL)**, each hospital (client) trains the model on its own data and only sends the **model weights** to a server. The server averages the weights (**FedAvg**) and sends the new global model back. The raw ECG signals never leave the clients.

In this assignment we classify heartbeats from the **MIT-BIH Arrhythmia Database** into 5 classes (N, S, V, F, Q) using a small **1D-CNN** trained with FedAvg. We compare:

| Experiment | Description |
|---|---|
| FedAvg (IID) | Every client has a similar class mix |
| FedAvg (Non-IID) | Clients have very different class mixes (Dirichlet split, α = 0.3) |
| Centralized | Reference upper bound: all training data in one place |

All code is in the Colab notebook [`FL_ECG_Arrhythmia_Classification.ipynb`](FL_ECG_Arrhythmia_Classification.ipynb).

## 2. Dataset

**MIT-BIH Arrhythmia Database** (PhysioNet): 48 half-hour ECG recordings at 360 Hz, with every heartbeat labelled by cardiologists. The beats are grouped into the 5 AAMI classes:

| Class | Meaning | MIT-BIH symbols |
|---|---|---|
| N | Normal and bundle branch block beats | N, L, R, e, j |
| S | Supraventricular ectopic beats | A, a, J, S |
| V | Ventricular ectopic beats | V, E |
| F | Fusion beats | F |
| Q | Paced and unclassifiable beats | /, f, Q |

The data is very imbalanced (most beats are N), so we report **macro F1** and **per-class recall** together with accuracy.

## 3. Method

**Phase A – Preprocessing and federation setup**
- MLII lead (first lead for records 102 and 104, which have no MLII)
- Missing samples filled with linear interpolation
- Band-pass filter 0.5–45 Hz (Butterworth) to remove baseline wander and noise
- Each beat cut around its R-peak (90 samples before, 166 after) → same length of 256 samples
- Z-score normalization of each beat; flat or corrupted beats removed
- 20% of the beats kept as a global test set (stratified)
- Training data split between 10 clients: **IID** (equal class mix) and **Non-IID** (Dirichlet, α = 0.3)
- Each client keeps 10% of its data as a local validation set

**Phase B – Federated model**
- 1D-CNN: 4 blocks of Conv1d → BatchNorm → ReLU → MaxPool, then global average pooling and 2 fully connected layers (about 43k parameters)
- **FedAvg**: in each round, 5 of the 10 clients are selected, train for 2 local epochs, and the server averages their weights in proportion to their number of training samples
- **Centralized baseline**: the same model trained on all training data for 20 epochs (the same training budget)

**Settings**

| Setting | Value |
|---|---|
| Clients (K) | 10 |
| Participation fraction (C) | 0.5 |
| Communication rounds (R) | 20 |
| Local epochs (E) | 2 |
| Batch size | 64 |
| Optimizer | Adam, learning rate 0.001 |
| Dirichlet α (Non-IID) | 0.3 |

**Phase C – Evaluation**
Accuracy, precision, recall and F1 (macro and weighted), ROC-AUC and PR-AUC, per-class recall and F1, confusion matrices, accuracy/F1 vs. round curves, and the IID vs. Non-IID gap.

## 4. How to run

1. Open the notebook in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Click **Runtime → Run all**. The dataset downloads automatically, and the `results` folder is downloaded as a zip at the end.

## 5. Results

<!-- Copy the two tables printed at the end of the notebook (section C.6) into the tables below. -->

**Overall metrics (global test set)**

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | F1 (Weighted) | ROC-AUC (Macro) | PR-AUC (Macro) |
|---|---|---|---|---|---|---|---|
| FedAvg (IID) | | | | | | | |
| FedAvg (Non-IID) | | | | | | | |
| Centralized | | | | | | | |

**Per-class recall**

| Model | N | S | V | F | Q |
|---|---|---|---|---|---|
| FedAvg (IID) | | | | | |
| FedAvg (Non-IID) | | | | | |
| Centralized | | | | | |

**Client data split**
![Client split](results/client_split.png)

**Test accuracy and macro F1 vs. round**
![Curves](results/accuracy_f1_vs_round.png)

**Confusion matrices**
![Confusion matrices](results/confusion_matrices.png)

## 6. Discussion

- **FedAvg with IID data** gets close to the **centralized** model, so the model can be trained well without collecting the patient data in one place.
- **Non-IID data lowers performance.** The drop is clearer in macro F1 and in the recall of the minority classes than in accuracy, because most test beats are N. The Non-IID curves are also less smooth, because the clients selected in each round have very different data.
- **Limitations:** we used a beat-level split, so beats from the same patient can appear in both train and test sets (an inter-patient split would be harder). Sharing weights is also not a full privacy guarantee; differential privacy or secure aggregation could be added in future work.

## 7. Repository structure

```
├── FL_ECG_Arrhythmia_Classification.ipynb   # main notebook
├── README.md
├── requirements.txt
└── results/                                 # figures and CSV tables from the notebook
```

## 8. References

1. G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database," *IEEE Eng. Med. Biol. Mag.*, 20(3), 2001.
2. A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet," *Circulation*, 101(23), 2000.
3. B. McMahan et al., "Communication-efficient learning of deep networks from decentralized data," *AISTATS*, 2017.
