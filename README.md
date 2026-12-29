# Privacy-Preserving Federated Learning for ECG Arrhythmia Classification
## 1. Overview
ECG recordings are private patient data, so hospitals usually cannot send them to one central server. In **Federated Learning (FL)**, each hospital (client) trains the model on its own data and only sends the **model weights** to a server. The server averages the weights (**FedAvg**) and sends the new global model back. The raw ECG signals never leave the clients.
In this assignment I classify heartbeats from the **MIT-BIH Arrhythmia Database** into 5 classes (N, S, V, F, Q) using a small **1D-CNN** trained with FedAvg. We compare:
| Experiment | Description |
|---|---|
| FedAvg (IID) | Every client has a similar class mix |
| FedAvg (Non-IID) | Clients have very different class mixes (Dirichlet split, α = 0.3) |
| Centralized | Reference upper bound: all training data in one place |
All code is in the Colab notebook [`FL_ECG_Arrhythmia_Classification.ipynb`](FL_ECG_Arrhythmia_Classification.ipynb).
## 2. Dataset
**MIT-BIH Arrhythmia Database** (PhysioNet): 48 half-hour ECG recordings at 360 Hz, with every heartbeat labelled by cardiologists. The beats are grouped into the 5 AAMI classes:
| Class | Meaning | MIT-BIH symbols | Beats | % |
|---|---|---|---|---|
| N | Normal and bundle branch block beats | N, L, R, e, j | 90,594 | 82.77 |
| S | Supraventricular ectopic beats | A, a, J, S | 2,781 | 2.54 |
| V | Ventricular ectopic beats | V, E | 7,235 | 6.61 |
| F | Fusion beats | F | 802 | 0.73 |
| Q | Paced and unclassifiable beats | /, f, Q | 8,040 | 7.35 |
| | | **Total** | **109,452** | |
The data is very imbalanced (most beats are N), so we report **macro F1** and **per-class recall** together with accuracy.
## 3. Method
**Phase A – Preprocessing and federation setup**
- MLII lead (first lead for records 102 and 104, which have no MLII)
- Missing samples filled with linear interpolation
- Band-pass filter 0.5–45 Hz (Butterworth) to remove baseline wander and noise
- Each beat cut around its R-peak (90 samples before, 166 after) → same length of 256 samples
- Z-score normalization of each beat; flat or corrupted beats removed
- 20% of the beats kept as a global test set (stratified): 87,561 training beats and 21,891 test beats
- Training data split between 10 clients: **IID** (equal class mix) and **Non-IID** (Dirichlet, α = 0.3)
- Each client keeps 10% of its data as a local validation set
**Phase B – Federated model**
- 1D-CNN: 4 blocks of Conv1d → BatchNorm → ReLU → MaxPool, then global average pooling and 2 fully connected layers (42,693 parameters)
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
All results are on the held-out global test set (21,891 beats) after the final round.
**Overall metrics**
| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | F1 (Weighted) | ROC-AUC (Macro) | PR-AUC (Macro) |
|---|---|---|---|---|---|---|---|
| FedAvg (IID) | 0.9830 | 0.9584 | 0.8612 | 0.9023 | 0.9820 | 0.9898 | 0.9339 |
| FedAvg (Non-IID) | 0.9471 | 0.8674 | 0.6936 | 0.7531 | 0.9399 | 0.9696 | 0.8310 |
| Centralized | 0.9869 | 0.9657 | 0.8884 | 0.9225 | 0.9864 | 0.9953 | 0.9540 |
**Per-class recall**
| Model | N | S | V | F | Q |
|---|---|---|---|---|---|
| FedAvg (IID) | 0.9974 | 0.6709 | 0.9489 | 0.7019 | 0.9869 |
| FedAvg (Non-IID) | 0.9958 | 0.7068 | 0.4686 | 0.3230 | 0.9739 |
| Centralized | 0.9970 | 0.7698 | 0.9744 | 0.7143 | 0.9863 |
**IID vs. Non-IID gap (FedAvg)**
| Metric | IID | Non-IID | Gap |
|---|---|---|---|
| Accuracy | 0.9830 | 0.9471 | 0.0359 |
| F1 (Macro) | 0.9023 | 0.7531 | 0.1492 |
| F1 (Weighted) | 0.9820 | 0.9399 | 0.0421 |
| Recall (Macro) | 0.8612 | 0.6936 | 0.1676 |
| PR-AUC (Macro) | 0.9339 | 0.8310 | 0.1029 |
**Client data split**
![Client split](results/client_split.png)
**Test accuracy and macro F1 vs. round**
![Curves](results/accuracy_f1_vs_round.png)
**Confusion matrices**
![Confusion matrices](results/confusion_matrices.png)
## 6. Discussion
- **FedAvg with IID data comes close to the centralized model.** It reached 98.30% accuracy and 0.902 macro F1, compared with 98.69% and 0.923 for centralized training. So the model can be trained well without collecting the patient data in one place.
- **Non-IID data lowers performance, and accuracy hides most of the drop.** Accuracy fell by only 3.6 points (to 94.71%), but macro F1 fell by about 15 points (to 0.753), because most test beats are N and N recall stayed above 0.99. The biggest losses were in the minority classes V (recall 0.95 → 0.47) and F (recall 0.70 → 0.32). S recall stayed about the same (0.67 → 0.71).
- **Non-IID training is unstable.** The Non-IID curves jump up and down from round to round. For example, test accuracy dropped to 0.81 in round 16 and 0.77 in round 18 before recovering to 0.95 in round 20. In each round the 5 selected clients have very different class mixes (for example, client 2 has 32,510 N beats and no S or V beats), so their updates pull the global model in different directions.
- **Limitations:** I used a beat-level split, so beats from the same patient can appear in both train and test sets (an inter-patient split would be harder). Sharing weights is also not a full privacy guarantee; differential privacy or secure aggregation could be added in future work.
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
