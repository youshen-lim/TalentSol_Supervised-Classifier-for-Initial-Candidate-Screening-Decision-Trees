# TalentSol - Applicant Tracking System Learning Project (Machine Learning Component)

This repository contains the machine learning component of the TalentSol project. The project studies whether a decision tree-based model can help prioritize applicants for a job role. It uses a public recruitment dataset from Kaggle. This is a learning project, and I have not deployed TalentSol for real hiring.

> **Current version: version 2.0.0 (v2.0.0), December 2026, a research release. Do not use this model for real hiring decisions.**
> I tested the saved model on 2,001 held-out rows. Its area under the receiver operating characteristic curve (ROC AUC) was 0.527, where 0.5 is chance. That is close to chance and does not show practical usefulness. The model also finds fewer of the suitable Female applicants (62.0%) than of the suitable Male applicants (74.1%). Version 1 (v1) reported higher scores, but its test rows included copies of its training rows. See [Results](#results), [Fairness](#fairness) and [Why the numbers dropped](#why-the-numbers-dropped).

## Versions

| Version | What it is | Where |
|---|---|---|
| **v2.0.0**, December 2026 | The version on this page. It splits off the test rows first, adds a group fairness audit, and does not score applicants on protected attributes | `main` |
| **Version 1.0 (v1.0)**, snapshot from November 2026; tag added December 23, 2026 | The original notebook (July 2025), model and data, with a corrected README | Tag [`v1.0`](https://github.com/youshen-lim/TalentSol_Supervised-Classifier-for-Initial-Candidate-Screening-Decision-Trees/tree/v1.0). The [`docs/v1.0`](docs/v1.0) folder archives exact copies of its README, notebook, model and data |

On this page, "v1" means the notebook at tag `v1.0`. The major version changed because the model's inputs changed, so v1 code cannot use the new model.

[CHANGELOG.md](CHANGELOG.md) lists every change from v1 and gives the reason for it. The [sister project](https://github.com/youshen-lim/TalentSol-ATS-Supervised-Classifier-for-Initial-Candidate-Screening-and-Prioritization-Regression) applies the same design to logistic regression. Its matching version is v3.0.0.

## What changed, in short

| | v1 | v2.0.0 | Why |
|---|---|---|---|
| Scoring inputs | Resume, Job Description, Job Roles, **Ethnicity** | Resume, Job Description, Job Roles | A screening model must not score people on a protected characteristic |
| Test data | 20% of the rows, drawn **after** oversampling | 2,001 held-out rows, which I split off before any modeling | 57.8% of the "Best Match" test rows in v1 were copies of training rows |
| Class balance | v1 oversampled "Best Match" rows before the split | No oversampling before the split | The labels were already close to even |
| Models | 16 configurations | One XGBoost family: a baseline and two ways of balancing Gender against the label | It answers one question properly instead of comparing 16 models on test rows that were not independent |
| Model choice | High precision among models that reached about 70% recall on the test split | A rule I wrote down before seeing any result | It prevents choosing by hindsight |
| Fairness | v1 did not test it | Selection rates and true positive rates by Ethnicity, Race, Gender and age band | The audit gives evidence instead of a statement |

## Dataset

The project uses `job_applicant_dataset.csv`, a comma-separated values (CSV) file from Kaggle: [Recruitment Dataset](https://www.kaggle.com/datasets/surendra365/recruitement-dataset). It has 10,000 rows, and 48.5% of them carry the label "Best Match".

- Kaggle describes it as "compiled from synthetic and publicly available job application data". I did not verify where each row came from or how the "Best Match" labels originated.
- Kaggle lists the license as "Database: Open Database, Contents: Database Contents".
- This repository does not include the dataset. The run used the file with this 256-bit Secure Hash Algorithm (SHA-256) value: `c2da2d07db70ef1e2ce71a838acb2eff5060132d01922ecfdc1bfbae83680c05`.
- The label differs strongly by Gender. "Best Match" applies to 35.4% of Female rows and 61.3% of Male rows.

## Metric of choice: recall

Recall is the share of real "Best Match" applicants the model selects. It is the priority metric, because missing a suitable applicant is the costlier mistake at first screening. The target is at least 70%, the same as in v1.

I use recall to set the cut-off, not to pick the settings, because selecting everyone would give 100% recall. I therefore report precision, selection rate and ROC AUC beside it.

| Question | Score to read |
|---|---|
| Does the model find enough suitable applicants? | Recall, beside the recall expected from random selection |
| How many of the selected applicants are suitable? | Precision |
| Does the model place suitable applicants above the others? | ROC AUC and average precision |
| Does a score of 0.60 mean a 60% chance? | Calibration. See [Limits of the Brier score](#limits-of-the-brier-score) |

## How it works

1. **Split first.** I group rows with identical model inputs, and a group never crosses the split. The split leaves 7,999 rows for training and 2,001 for the test.
2. **Features.** HashingVectorizer turns the words of the job description and the resume into numbers, in 16,384 columns each. It stores no word list. The pipeline also adds one-hot encoded columns for Job Roles.
3. **Search.** The search compares six settings: a tree depth of 3, 5 or 7, with 100 or 300 trees. It uses 5-fold grouped cross-validation on training rows only and chooses by average precision.
4. **Two balancing methods.** Both methods work inside each training fold. *Reweighting* gives each Gender equal total weight on each label [1]. *Resampling* aims for the same balance by repeating and dropping rows. Only this step uses Gender. The model never takes it as a scoring input.
5. **Rule set in advance.** Reweighting is the default. To replace it, resampling must win by a set margin with a statistically significant result. The rule makes this comparison on a selection part of the training data.
6. **Threshold.** The cut-off is the highest score that reaches 70% recall on out-of-fold training predictions.
7. **Test once.** The test rows confirm the choice. They never change it.

## Modeling and Evaluation

### Models in v2.0.0

All three versions use HashingVectorizer and XGBoost. XGBoost is a **decision tree-based ensemble**. It builds regression trees one after another and adds up their scores [2]. Research papers also list it among "tree-based models" [3]. It is not a single decision tree, so you cannot read it as one simple flowchart.

| Model | Balancing | Chosen settings | Role |
|---|---|---|---|
| Baseline | None. The labels are already close to even | Depth 5, 100 trees | Reference for comparison |
| **Reweighted** | Gender against the label, by row weights | Depth 5, 300 trees | **The saved model** |
| Resampled | Gender against the label, by repeating and dropping rows | Depth 5, 300 trees | Challenger to the default |

I also train one model with Ethnicity added back, only to measure its effect. I never save it.

### Models compared in v1

v1 trained and compared 16 models. v2.0.0 does not retrain them. I list them here as a record of the earlier comparison, with v1's own test scores at its tuned cut-offs.

| # | v1 model | Recall | Precision | ROC AUC |
|---|---|---|---|---|
| 1 | Decision Tree with CountVectorizer | 0.752 | 0.528 | 0.552 |
| 2 | Decision Tree with term frequency-inverse document frequency (TF-IDF) | 0.200 | 0.557 | 0.557 |
| 3 | Decision Tree with HashingVectorizer | 0.819 | 0.526 | 0.559 |
| 4 | Decision Tree with Word2Vec | 0.720 | 0.540 | 0.574 |
| 5 | Decision Tree with FastText | 0.464 | 0.551 | 0.574 |
| 6 | Averaging ensemble of models 1 to 5 | 0.689 | 0.547 | 0.606 |
| 7 | Voting ensemble of single trees | 0.733 | 0.547 | 0.603 |
| 8 | Stacking ensemble of single trees | 0.690 | 0.558 | 0.601 |
| 9 | Random Forest | 0.731 | 0.533 | 0.569 |
| 10 | Extra Trees | 0.728 | 0.525 | 0.569 |
| 11 | Gradient Boosting | 0.709 | 0.542 | 0.594 |
| 12 | **XGBoost (v1's saved model)** | 0.703 | 0.567 | 0.624 |
| 13 | LightGBM | 0.718 | 0.560 | 0.606 |
| 14 | AdaBoost | 0.699 | 0.548 | 0.598 |
| 15 | Hybrid Voting ensemble | 0.698 | 0.551 | 0.605 |
| 16 | Hybrid Stacking ensemble | 0.701 | 0.567 | 0.621 |

**Do not compare these scores with the v2.0.0 results, and do not use them to rank the 16 models.** Every v1 model used Ethnicity as an input. Its test split also contained copies of training rows, which favors models that memorize. I kept XGBoost with HashingVectorizer because it was v1's saved model, not because this table proves it is best. The next section explains each model.

### What each v1 model means

A model here has two parts: a method that turns text into numbers, and a method that learns from those numbers. All 16 models also used one-hot encoded columns for Job Roles and Ethnicity.

**Turning text into numbers**

| Method | What it does | Used by |
|---|---|---|
| CountVectorizer | Counts how often each word appears in a text | Model 1 |
| TF-IDF | Gives a word more weight when it is frequent in one text but rare across all texts | Model 2 |
| HashingVectorizer | Uses a formula to place each word in one of a fixed number of columns [12]. It stores no word list, so it saves memory, but different words can share a column | Models 3 and 9 to 14 |
| Word2Vec | Learns a list of 100 numbers for each word, so that words used in similar ways get similar numbers [13]. v1 averaged them over each text | Model 4 |
| FastText | Extends Word2Vec with pieces of words, so it can also handle words it has not seen [14]. v1 averaged the word numbers over each text | Model 5 |

**Learning from the numbers**

| Method | What it does | Models |
|---|---|---|
| Decision Tree | Asks a series of yes-or-no questions about the inputs until it reaches a score. You can read a small tree as a flowchart | 1 to 5 |
| Averaging ensemble | Takes the plain average of the scores from models 1 to 5. An ensemble is a group of models that work together | 6 |
| Voting ensemble | Averages the scores of its member models ("soft voting"). Its members were the trees from models 1, 2, 4 and 5 | 7 |
| Stacking ensemble | Trains a second model, here logistic regression, to combine the scores of its members [15]. It had the same four members as the voting ensemble | 8 |
| Random Forest | Builds many trees separately and averages them. Each tree sees a random sample of rows, and each split considers a random set of columns [5] | 9 |
| Extra Trees | Works like a Random Forest, but also picks the split points at random [16]. In v1, each tree used all the rows it was given, not a random sample | 10 |
| Gradient Boosting | Builds small trees one after another. Each new tree corrects the errors that remain [17] | 11 |
| **XGBoost** | A faster form of gradient boosting that also penalizes complex trees [2] | 12 |
| LightGBM | Another fast form of gradient boosting. It groups values into bins and merges columns that are mostly zeros, which saves work [18]. v1 did not use its optional row sampling | 13 |
| AdaBoost | Builds small trees one after another. Each new tree gives more weight to the rows that earlier trees got wrong [19] | 14 |
| Hybrid Voting and Hybrid Stacking | Combine eight members by voting or by stacking: models 1, 2 and 9 to 14 | 15 and 16 |

The main difference is how the trees work together. Random Forest and Extra Trees build separate trees and average them. Boosting methods build trees in order, so each tree depends on the ones before it.

These explanations come from the v1 README and the summary in the v1 notebook. I shortened them, checked them against the v1 code and added the research papers. I also corrected one detail: the v1 README says AdaBoost used a decision tree "stump", but the tuned model used trees up to four levels deep.

## Results

The test split has 2,001 rows, and 48.7% of them are "Best Match". Each model uses its own threshold.

| | Baseline | **Reweighted (saved model)** | Resampled |
|---|---|---|---|
| **Recall** (target 0.70) [95% interval] | 0.706 [0.678, 0.734] | **0.696 [0.668, 0.724]** | 0.724 [0.697, 0.750] |
| Recall expected from picking the same share at random | 0.688 | **0.668** | 0.694 |
| ROC AUC (0.5 = chance) | 0.527 | **0.527** | 0.537 |
| Average precision (0.487 = chance) | 0.494 | **0.494** | 0.504 |
| Precision | 0.500 | **0.507** | 0.508 |
| Specificity | 0.330 | **0.359** | 0.335 |
| F1 score (the harmonic mean of precision and recall) | 0.586 | **0.587** | 0.597 |
| Brier score (0.250 = the same score for everyone) | 0.247 | **0.255** | 0.254 |
| Share of applicants selected | 68.8% | **66.8%** | 69.4% |

- **The saved model lands just under the recall target and adds very little.** It finds 69.6% of "Best Match" applicants by selecting 66.8% of everyone. Picking 66.8% at random would find about 66.8% of them, so the gain is about 3 percentage points [0.7, 5.0]. Of the applicants the model selects, 50.7% are "Best Match". Random picking would give 48.7%. Selecting everyone would give a higher F1 score (0.655).
- **The rule chose reweighting by default, not because it won.** Resampling did not meet either condition of the rule.
- **Reweighting was not better than the baseline.** Of the 12 measures I tested, only the Brier score differed significantly, and it was worse. Its probability value (p-value) was 0.002 after the Holm adjustment for multiple tests.
- **The cut-off is sensitive.** For the saved model, 11.8% of test rows score within 0.02 of the threshold.

### Why the numbers dropped

| | v1, XGBoost | v2.0.0, saved model |
|---|---|---|
| ROC AUC | 0.624 | 0.527 |
| Scored on | A 20% split drawn after oversampling. 28.9% of all its rows, and 57.8% of its "Best Match" rows, were copies of training rows | 2,001 rows kept out of training |
| Used Ethnicity as an input | Yes | No |

These two numbers measure different things, so they do not show that the model became worse. A model can score a copied row well by remembering it. Published work shows that oversampling before the split gives overly optimistic results [4].

### Did more trees help?

**No. In this project, the extra trees made the scores more extreme without making the ranking better.**

XGBoost adds each new tree to correct the errors that remain on the training rows. When the signal is weak, later trees can fit details of those rows that do not carry over to new ones. The search chose 300 trees over 100 for the reweighted model, but the gain in average precision was only 0.0005 (0.5126 against 0.5121). The spread between folds was about 0.012, so this gain was too small to matter.

I then scored the saved model with only its first trees. This needs no new training, because the first 100 of its 300 trees are the same as a 100-tree model.

| Trees used | ROC AUC, training rows | ROC AUC, test rows | Brier score, test rows | Scores below 0.3 or above 0.7 |
|---|---|---|---|---|
| 25 | 0.668 | 0.533 | 0.243 | 4% |
| 50 | 0.728 | 0.524 | 0.244 | 4% |
| 100 | 0.789 | 0.526 | 0.247 | 6% |
| 200 | 0.843 | 0.527 | 0.251 | 9% |
| 300 (saved) | 0.876 | 0.527 | 0.255 | 12% |

- **Training scores kept rising and test scores did not.** That pattern is consistent with overfitting.
- **The probabilities got worse.** From 100 to 300 trees, the Brier score rose by 0.008 [0.006, 0.011]. ROC AUC changed by 0.001 [-0.010, 0.013], which is no clear change.
- **This is specific to boosting.** A random forest averages separate trees, so adding trees does not make it overfit in the same way [5].

Section 9d of the notebook repeats the comparison of 100 and 300 trees for all three models. It uses the test rows and the out-of-fold training rows. Out-of-fold means that the model scoring a row did not learn from that row.

| Model | Rows | Brier score, 100 trees | Brier score, 300 trees | Change in ROC AUC [95% interval] |
|---|---|---|---|---|
| Baseline | Out-of-fold | 0.248 | 0.256 | 0.001 [-0.006, 0.007] |
| Baseline | Test | 0.247 | 0.254 | 0.003 [-0.009, 0.016] |
| Reweighted | Out-of-fold | 0.248 | 0.257 | -0.001 [-0.007, 0.005] |
| Reweighted | Test | 0.247 | 0.255 | 0.001 [-0.011, 0.012] |
| Resampled | Out-of-fold | 0.249 | 0.260 | -0.006 [-0.012, 0.000] |
| Resampled | Test | 0.247 | 0.254 | 0.003 [-0.009, 0.015] |

The result is the same in all six comparisons. The Brier score gets worse by 0.008 to 0.010, and every 95% interval for that change stays above zero. ROC AUC shows no clear change.

I made these checks after seeing an earlier full run, so I did not use them to change the model. Choosing the number of trees from the test rows would tune the model on its own test. A later version could stop adding trees when a validation part of the training data stops improving. You can repeat the first table with [`docs/v2.0.0/tree_count_check.py`](docs/v2.0.0/tree_count_check.py).

Before the full run, I also compared the baseline settings with 10 stronger regularization and pruning settings, on training rows only. None raised average precision, so I kept the settings unchanged. That check used 100 trees and did not test the number of trees.

### Limits of the Brier score

The Brier score is the average squared distance between each score and the true answer (0 or 1) [6]. Lower is better. **I do not use it to rank applicants or to choose the model.**

1. **It mixes several things.** It combines how trustworthy the probabilities are, how well they separate applicants, and how mixed the labels are [7]. A lower score does not always mean better calibrated probabilities.
2. **It can change when the ranking does not.** If I pull every score of the saved model closer to 0.485, the order stays the same and ROC AUC stays at 0.527. The Brier score still falls from 0.255 to 0.248.
3. **It depends on the mix of applicants.** This dataset has 48.5% "Best Match" labels. A real applicant pool may have far fewer. I repeated the calculation as if only 10% of the test applicants were "Best Match", and changed nothing else. The model scored 0.254, but giving everyone a score of 0.10 would get 0.090. Precision fell from 0.507 to 0.108. Recall and ROC AUC did not change. Comparing Brier scores between applicant pools with different shares of suitable applicants can therefore mislead [8].

The saved model's Brier score (0.255) is worse than giving everyone the same score (0.250). Treat its scores only as an order, and remember that the order is only slightly better than chance.

### What balancing does and does not do

- **I dropped oversampling before the split.** It copied some rows into both parts and left out 1,740 real "Best Match" rows.
- **I did not balance the labels in the baseline.** They are already 48.5% and 51.5%. One study of risk models found that such corrections did not improve ROC AUC and led to strongly miscalibrated probabilities [9]. That study used logistic regression, so it supports this choice but does not prove it for XGBoost.
- **I kept balancing Gender against the label, inside training only.** Test rows keep the mix found in the dataset.
- **Reweighting changes** the scores, the threshold and every measure that depends on the threshold. It also trains a different model, so some applicants change places.
- **It does not prepare the model for a new applicant pool.** A new pool needs new labelled data, a new check of the probabilities and a new threshold.
- **I did not create synthetic rows.** The labels are not imbalanced, and a generator learns only from the same rows. It cannot add new facts about who is suitable. One study also found that balancing did not improve strong models, including XGBoost [10].

## Fairness

I audited the test split by Ethnicity (21 groups), Race (3), Gender (2) and age band (4). The true positive rate (TPR) is the share of real "Best Match" applicants the model selects. The table shows the saved model.

| Attribute | Selection rate ratio, lowest ÷ highest [95% interval] | p-value | TPR gap, highest − lowest [95% interval] | p-value |
|---|---|---|---|---|
| Ethnicity | 0.680 [0.450, 1.034] | 0.039 | 0.312 [-0.021, 0.645] | 0.160 |
| Race | 0.968 [0.882, 1.064] | 0.683 | 0.033 [-0.051, 0.117] | 0.656 |
| **Gender** | 0.956 [0.900, 1.016] | 0.151 | **0.122 [0.063, 0.180]** | **0.001** |
| Age band | 0.915 [0.792, 1.056] | 0.229 | 0.082 [-0.034, 0.199] | 0.254 |

- **The Gender gap in TPR passes the adjusted cut-off of 0.05 / 8 = 0.00625.** The model finds 62.0% of Female and 74.1% of Male "Best Match" applicants. This is a second reason not to use the model.
- **Balancing did not reduce that gap and appears to have widened it.** On the test rows, the gap was 0.046 for the baseline, 0.122 for the saved model and 0.104 for the resampled model. The increase from the baseline to the saved model was 0.076 [0.021, 0.125]. It was not significant after the Holm adjustment (p-value 0.16). The out-of-fold training rows are a larger sample and point the same way. There the gap was 0.022 for the baseline and 0.069 for the saved model, an increase of 0.047 [0.019, 0.074]. More trees do not explain it, because the increase is also there when every model uses 100 trees. I ran this out-of-fold check after seeing the results, without adjusting for multiple tests, so it is a warning and not proof.
- **The rule did not compare the saved model with the baseline.** It only chose between the two balancing methods. I kept its choice, because changing it after seeing the results would be choosing by hindsight.
- **The other seven tests did not pass the adjusted cut-off. That does not show the model is fair on them.** Some groups are small and the tests have limited power, so they can miss real gaps. The Ethnicity selection ratio of 0.680 needs attention in any later version.
- **The text partly reveals age.** A simple probe guessed the age band with 49.9% balanced accuracy, against 25% by chance. Leaving a column out does not remove its signal. The same probe was at chance for Ethnicity, Race and Gender. That does not prove the text carries no signal for them.
- **Ethnicity mattered when I added it back.** In the separate comparison model, changing only the Ethnicity value changed the decision for 246 of 2,001 test applicants (12.3%). The saved model does not take Ethnicity.
- **Training used Gender** to compute the balancing weights. The legal status of that step in hiring is unresolved. It would need legal advice before any real use.

You can check these figures. Join `row_index` in the run output file `predictions/arms_test.csv` to the zero-based row position in the Kaggle CSV file.

## Files

| File | What it is |
|---|---|
| `TalentSol-Supervised-Classifier-for-Candidate-Screening-DecisionTree.ipynb` | The executed notebook, exactly as it ran on Google Colab |
| [`docs/v2.0.0/TalentSol_Decision_Tree_Candidate_Screening_v2.0.0_executed_notebook.pdf`](docs/v2.0.0/TalentSol_Decision_Tree_Candidate_Screening_v2.0.0_executed_notebook.pdf) | A Portable Document Format (PDF) copy of the executed notebook for easy reading. It shows all code and output from run `20261231T202729Z-c5763b70`. The notebook file remains the official record |
| `docs/v2.0.0/tree_count_check.py` | A short script that repeats the check in [Did more trees help?](#did-more-trees-help) |
| `model/dt_talentsol_xgb_no_protected_attributes.joblib` | The saved pipeline (reweighted). The file name refers to its scoring inputs |
| `model/dt_decision_threshold.json` | The threshold, with the SHA-256 value of the model it belongs to |
| `model/dt_model_card.json` | The full record of settings, evidence, results and limits |
| `CHANGELOG.md` | Every change from v1, with reasons |
| `docs/v1.0/README.md` | The v1 README, unchanged |
| `docs/v1.0/TalentSol-Supervised-Classifier-for-Candidate-Screening-DecisionTree.ipynb` | The v1 notebook, unchanged |
| `docs/v1.0/best_performing_model_pipeline.joblib` | The v1 model, unchanged. Kept for the record only. It uses Ethnicity as an input, so do not use it to screen applicants |
| `docs/v1.0/upsampled_training_data.csv` | The v1 oversampled training data, unchanged. Kept for the record only. Do not train or test a new model on it, because it contains repeated rows |

I keep the complete run output out of `main`. It belongs to the v2.0.0 GitHub release. If the [releases page](https://github.com/youshen-lim/TalentSol_Supervised-Classifier-for-Initial-Candidate-Screening-Decision-Trees/releases) does not list that release yet, I am still preparing it. The output contains predictions, search results, fairness tables, figures and the baseline model. It also contains a manifest with a SHA-256 value for every generated artifact.

## Using the saved model

Use the model for study only. Install `requirements.txt`, and only load joblib files you trust.

```python
import json, joblib, pandas as pd

model = joblib.load("model/dt_talentsol_xgb_no_protected_attributes.joblib")
threshold = json.load(open("model/dt_decision_threshold.json"))["threshold"]

applicants = pd.DataFrame([{"Job Description": "...", "Resume": "...", "Job Roles": "Data Scientist"}])
score = model.predict_proba(applicants)[:, 1]
best_match = score >= threshold
```

Do not call `model.predict()`. It uses 0.5 instead of the saved threshold. Do not use v1's threshold of 0.5027 either, because it belongs to the v1 model.

## Running the notebook

Open the notebook in Google Colab and choose a central processing unit (CPU) runtime. Put the CSV file in `MyDrive/TalentSol/` or upload it when the notebook asks. Set `FAST_MODE = True` for a quick check. The full run took 12 minutes on a Google Colab runtime with 8 processors and 51 GB of memory.

The notebook does not need a graphics processing unit (GPU) or a tensor processing unit (TPU). The code never asks XGBoost for another device, and XGBoost uses the CPU by default [11].

## Limitations

- **Performance is close to chance.** The results do not show practical usefulness.
- **The model misses more suitable Female applicants than Male applicants.** See [Fairness](#fairness).
- **One dataset, partly synthetic.** Results may not carry over to real applicants. I did not verify what the label means.
- **One split.** A different random split would give somewhat different numbers.
- **I used the test rows more than once.** The fairness audit, the method comparisons, the checks on the number of trees and two earlier runs (one quick, one full) all used them. The earlier full run gave identical predictions and scores. The sister project uses the same test rows. None of these changed the model. Further tuning against this test split would make the results less trustworthy.
- **Scores are not probabilities,** and the threshold is sensitive.
- **Text can carry protected information,** as the age probe shows. Resumes that copy words from the job description may also score higher without fitting better.
- **HashingVectorizer keeps no word names,** so I cannot list the words that drive a score.
- **Gaps in testing.** I have not done a legal review, measured latency or cost, or tested with real applicants.

A production system would also need an independent bias audit, validation on its own applicants, legal review and monitoring. A person would need to review every recommendation. Applicants would need a way to ask for a human review.

### Notes on the notebook

I published the notebook exactly as it ran and did not edit its text afterwards. Please read these notes with it:

- The notebook's saved settings still name a tensor processing unit (TPU) runtime. That is only a setting. The run itself recorded 8 processors, 51 GB of memory, no GPU and no TPU.
- The notebook's legal notes are dated and are not legal advice. Check the current status before relying on them.
- The [PDF copy](docs/v2.0.0/TalentSol_Decision_Tree_Candidate_Screening_v2.0.0_executed_notebook.pdf) shows all code and output if GitHub's preview hides any of it.

## References

1. Kamiran, F., & Calders, T. (2012). [Data preprocessing techniques for classification without discrimination](https://doi.org/10.1007/s10115-011-0463-8). *Knowledge and Information Systems*, 33(1), 1-33.
2. Chen, T., & Guestrin, C. (2016). [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754). *KDD '16*, 785-794.
3. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). [Why do tree-based models still outperform deep learning on typical tabular data?](https://arxiv.org/abs/2207.08815) *NeurIPS 2022 Datasets and Benchmarks*.
4. Vandewiele, G., et al. (2021). [Overly optimistic prediction results on imbalanced data](https://arxiv.org/abs/2001.06296). *Artificial Intelligence in Medicine*, 111, 101987.
5. Breiman, L. (2001). [Random Forests](https://doi.org/10.1023/A:1010933404324). *Machine Learning*, 45, 5-32.
6. Brier, G. W. (1950). [Verification of forecasts expressed in terms of probability](https://doi.org/10.1175/1520-0493%281950%29078%3C0001:VOFEIT%3E2.0.CO;2). *Monthly Weather Review*, 78(1), 1-3.
7. Murphy, A. H. (1973). A new vector partition of the probability score. *Journal of Applied Meteorology*, 12, 595-600.
8. Hoessly, L. (2026). [On misconceptions about the Brier score in binary prediction models](https://pmc.ncbi.nlm.nih.gov/articles/PMC12818272/). *Global Epidemiology*, 11, 100242.
9. van den Goorbergh, R., et al. (2022). [The harm of class imbalance corrections for risk prediction models](https://pmc.ncbi.nlm.nih.gov/articles/PMC9382395/). *Journal of the American Medical Informatics Association*.
10. Elor, Y., & Averbuch-Elor, H. (2022). [To SMOTE, or not to SMOTE?](https://arxiv.org/abs/2201.08528) *arXiv:2201.08528*.
11. XGBoost documentation. [XGBoost Parameters](https://xgboost.readthedocs.io/en/stable/parameter.html).
12. Weinberger, K., et al. (2009). [Feature hashing for large scale multitask learning](https://doi.org/10.1145/1553374.1553516). *ICML '09*, 1113-1120.
13. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781). *arXiv:1301.3781*.
14. Bojanowski, P., Grave, E., Joulin, A., & Mikolov, T. (2017). [Enriching Word Vectors with Subword Information](https://doi.org/10.1162/tacl_a_00051). *Transactions of the Association for Computational Linguistics*, 5, 135-146.
15. Wolpert, D. H. (1992). [Stacked generalization](https://doi.org/10.1016/S0893-6080%2805%2980023-1). *Neural Networks*, 5(2), 241-259.
16. Geurts, P., Ernst, D., & Wehenkel, L. (2006). [Extremely randomized trees](https://doi.org/10.1007/s10994-006-6226-1). *Machine Learning*, 63, 3-42.
17. Friedman, J. H. (2001). [Greedy function approximation: A gradient boosting machine](https://doi.org/10.1214/aos/1013203451). *The Annals of Statistics*, 29(5), 1189-1232.
18. Ke, G., et al. (2017). [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html). *NeurIPS 2017*, 3146-3154.
19. Freund, Y., & Schapire, R. E. (1997). [A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting](https://doi.org/10.1006/jcss.1997.1504). *Journal of Computer and System Sciences*, 55(1), 119-139.

## License

The [Massachusetts Institute of Technology (MIT) License](LICENSE) covers the code. The dataset has its own license, shown above.
