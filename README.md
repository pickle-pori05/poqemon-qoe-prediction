# QoE prediction on the PoQeMoN dataset

Course project for **Data Learning: From Theory to Practice** (Télécom SudParis, 2026).

**Authors:** Misato Kanayama, Yasmin Reis

We compare machine learning models that predict the **quality of experience (QoE)** of mobile video sessions.
The target is the **MOS** (Mean Opinion Score), a rating from 1 (bad) to 5 (excellent) given by the user after each video.

---

## 1. Get the data

The data comes from the PoQeMoN QoE dataset by L. Amour, S. Souihi and A. Mellouk:
<https://github.com/Lamyne/Poqemon-QoE-Dataset>

`data/pokemon.csv` is included in this repository (copied from the original dataset, with credit to the authors).

The file has 1543 video sessions, 181 users and 23 columns. It has no missing values.

---

## 2. Install

You need **Python 3.10 or newer**.

```bash
git clone https://github.com/pickle-pori05/poqemon-qoe-prediction.git
cd poqemon-qoe-prediction
pip install -r requirements.txt
```

`requirements.txt` includes `mord`, the library used for ordinal regression in notebook 04.

**Google Colab:** upload a notebook with *File → Upload notebook*. When the first cell asks for it, upload the data file (`pokemon.csv` for notebook 01, `pokemon_clean.csv` for notebooks 03 and 04). Notebook 04 installs `mord` by itself. In Colab, all files are saved next to the notebook, so download the results before closing the session.

---

## 3. Run the analysis

Open the `notebooks/` folder and run the notebooks **in this order**, each one from top to bottom (*Run All*):

| Notebook | What it does | Output | Time |
|---|---|---|---|
| `01_data_cleaning.ipynb` | Removes errors and duplicates, applies a log to buffering time, groups rare phone models, defines the feature groups | `data/pokemon_clean.csv` | a few seconds |
| `03_models.ipynb` | Shows why a single 80/20 split is unstable, then compares 5 regression models with **nested cross-validation by user** (5 outer folds, grid search inside each fold), with RMSE, MAE, QWK, macro F1, accuracy and the confusion matrix. Also runs the leakage experiment and computes feature importance | `results/results_*.csv`, `figures/fig_*.png` | about 5–20 minutes |
| `04_ordinal_models.ipynb` | Tries 3 ideas to fix the "never predicts 5" problem with the **same nested cross-validation**: learned rounding thresholds, classifiers with class weights, and ordinal regression. Also tests whether the models can rank neighbouring scores (AUC) | `results/results_04_*.csv`, `figures/fig_04_*.png` | about 3–5 minutes |

No manual changes are needed between notebooks. Run `01` first: notebooks `03` and `04` read `data/pokemon_clean.csv`.

A first version of the model notebook (`02_models.ipynb`, one 80/20 split) was replaced by `03_models.ipynb`. It is still available in the Git history.

---

## 4. Project status

| Step | Status |
|---|---|
| Data exploration (Google Sheets) and cleaning (`01`) | ✅ Done |
| Regression models with nested cross-validation and new metrics (`03`) | ✅ Done |
| Models for ordered scores: thresholds, class weights, ordinal regression (`04`) | ✅ Done |
| Report and slides | ✅ Done |

**Main findings**
- Buffering time and frame rate are the most useful features.
- Using the QoF columns lowers the error a lot (random forest MAE 0.525 → 0.274), which confirms the data leakage.
- With the same random forest, 10 different 80/20 splits give a test MAE from 0.493 to 0.556: the score depends on which 37 users are in the test set. With nested cross-validation, random forest and gradient boosting reach MAE ≈ 0.525 (baseline 0.810).
- The regression models almost never predict a 5: they are pulled towards the average. RMSE and MAE hide this, so we also use QWK, macro F1 and the confusion matrix.
- Learned thresholds give the best QWK (random forest, 0.709) but still almost no 5s. Classifiers with class weights find about half of the 5s, but get many 4s wrong. Ordinal regression behaves like linear regression.
- The models separate low scores well (AUC 1 vs 2: 0.84) but **cannot separate 4 from 5** (AUC ≈ 0.55): sessions rated 4 and 5 have almost the same technical quality. The difference depends on the user, not on the measured data.

---

## 5. Project documents

| Document | Content |
|---|---|
| [Progress tracker (Google Sheets)](https://docs.google.com/spreadsheets/d/1q4nieVw0c8ZD5oobeMiUqzs70FPiD3DUAjaICpfXA_w/edit?gid=0#gid=0) | Tasks, weights, person in charge and status of each part of the project. |
| [Project notes (Google Docs)](https://docs.google.com/document/d/1WUGj584riyOK9JaXnVaJtsPZxpYET7iWq5yvSRIluvg/edit?tab=t.0) | Report. |
| [Presentation](https://docs.google.com/presentation/d/1SdB1WjK-YJWZjORAQnkepoQsCxMKMtwjrjTBlK-va4g/edit?slide=id.p1#slide=id.p1) | Slides. |

These documents are only for organising our work. All results come from the notebooks.

---

## 6. Main choices

| Choice | Reason |
|---|---|
| The QoF columns (`QoF_begin`, `QoF_shift`, `QoF_audio`, `QoF_video`) are **not** used in the main experiments | They are the user's own ratings, given at the same time as MOS. They would not be available in a real prediction situation (data leakage). |
| The data is split **by user** | Each user has about 8.5 sessions. Testing on new users gives an honest score. |
| Network type, operator and phone model are **one-hot encoded** | These codes are categories, not quantities. |
| A **baseline** that always predicts the average (03) or the most frequent score (04) | Half of the scores are 4, so every model must beat this simple guess. |
| **Nested cross-validation** by user instead of one test split | With only 37 test users, the score depended on who was in the test set. Nested CV tests every user once and gives a mean ± standard deviation. |
| **QWK, macro F1, recall per score and confusion matrix** in addition to RMSE and MAE | MOS is an ordered and unbalanced score. RMSE and MAE hide that the models almost never predict 5. |
| Models in 03: linear (Ridge), decision tree, random forest, gradient boosting; in 04: learned thresholds, class weights, **ordinal regression** | From simple to complex models (03), then models designed for ordered and unbalanced scores (04). |

---

## 7. Reproducibility

- Random seed: **42** everywhere (`RANDOM_SEED` in each notebook).
- Outer folds: `StratifiedGroupKFold` (5 folds, by `user_id`, shuffled with seed 42). Notebooks 03 and 04 use the **same users in the same folds**.
- Inner folds: `GroupKFold` (5 folds, by `user_id`). The grid search chooses the settings with the lowest RMSE (03) or the best QWK (04).
- Single-split experiment (03): `GroupShuffleSplit`, 20% of users in the test set, seeds 0 to 9.
- Software versions: see `requirements.txt`. Tested with Python 3.13 (Anaconda): pandas 2.3, numpy 2.3, matplotlib 3.10, scikit-learn 1.7.

---

## 8. Repository structure

```
.
├── README.md
├── requirements.txt
├── .gitignore                 ← data/pokemon_clean.csv is not uploaded (notebook 01 recreates it)
├── data/
│   └── pokemon.csv            ← original data
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 03_models.ipynb
│   └── 04_ordinal_models.ipynb
├── results/                   ← result tables (.csv) made by notebooks 03 and 04
└── figures/                   ← figures (.png) made by notebooks 03 and 04
```

---

## 9. Use of generative AI

We used **Claude (Anthropic)** to explain machine learning concepts, to suggest cleaning rules, and to draft code and this README.
We checked the output by running every notebook from start to end, by comparing the results with our own calculations in Google Sheets (MOS counts, correlations, group averages), and by discussing each choice together.

*To complete at the end of the project with each member's tools and tasks.*

---

## 10. References

- L. Amour, S. Souihi, S. Hoceini, A. Mellouk. *Building a Large Dataset for Model-based QoE Prediction in the Mobile Environment.* ACM MSWiM 2015, pp. 313–317.
- PoQeMoN QoE dataset: <https://github.com/Lamyne/Poqemon-QoE-Dataset>
- F. Pedregosa et al. *Scikit-learn: Machine Learning in Python.* JMLR 12, 2011.
- mord: ordinal regression in Python. <https://github.com/fabianp/mord>
