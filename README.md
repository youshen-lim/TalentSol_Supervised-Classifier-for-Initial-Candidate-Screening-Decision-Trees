# TalentSol - Applicant Tracking System Learning Project (Machine Learning Component)

This repository contains the machine learning component of the TalentSol project. The project studies whether a decision tree-based model can help prioritize applicants for a job role. It uses a public recruitment dataset from Kaggle. This is a learning project, and I have not deployed TalentSol for real hiring.

> **Current version: version 2.0.0 (v2.0.0), December 2026, a research release. Do not use this model for real hiring decisions.**
> I tested the saved model on 2,001 held-out rows. Its area under the receiver operating characteristic curve (ROC AUC) was 0.527, where 0.5 is chance. That is close to chance and does not show practical usefulness. The model also finds fewer of the Female applicants labelled "Best Match" (62.0%) than of the Male applicants with that label (74.1%). Version 1 (v1) reported higher scores, but its test rows included copies of its training rows. See [Results](#results), [Fairness](#fairness) and [Why the numbers dropped](#why-the-numbers-dropped).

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

### What the label follows

The "Best Match" label closely follows Job Role and Gender together. Those two columns alone predict it correctly for 89.7% of the test rows. I found no clear link to resume content. Scores on this page measure agreement with this label, not whether an applicant is suitable.

| Job Role | Female rows labelled "Best Match" | Male rows labelled "Best Match" |
|---|---|---|
| Nurse | 89.9% | 9.8% |
| Teacher | 86.4% | 19.1% |
| Software Engineer | 13.4% | 94.0% |
| Electrician | 6.6% | 91.2% |

In the full dataset, 32 of the 51 job roles strongly favor Male rows and 17 strongly favor Female rows. The other two, AI Researcher and Legal Consultant, have low rates for both. For the 89.7% figure, I learned the rate for each job role and Gender from the training rows, then scored the test rows.

The saved model does not take Gender as an input, which helps explain why its scores are close to chance. Adding Gender would raise the scores by copying this pattern. The two balancing methods even out Gender across the whole dataset, not within each job role.

## Metric of choice: recall

Recall is the share of real "Best Match" applicants the model selects. It is the priority metric, because I treat missing an applicant labelled "Best Match" as the costlier mistake at first screening. The target is at least 70%, the same as in v1.

I use recall to set the cut-off, not to pick the settings, because selecting everyone would give 100% recall. I therefore report precision, selection rate and ROC AUC beside it.

| Question | Score to read |
|---|---|
| Does the model find enough applicants labelled "Best Match"? | Recall, beside the recall expected from random selection |
| How many of the selected applicants are labelled "Best Match"? | Precision |
| Does the model place applicants labelled "Best Match" above the others? | ROC AUC and average precision |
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

All three models use HashingVectorizer and XGBoost. XGBoost is a **decision tree-based ensemble**. It builds regression trees one after another and adds up their scores [2]. Research papers also list it among "tree-based models" [3]. It is not a single decision tree, so you cannot read it as one simple flowchart.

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

The test split has 2,001 rows, and 48.7% of them are "Best Match". Each model uses its own threshold. The main scores come first, then the [charts](#charts). The [full tables](#all-metrics-and-tables) are at the end of this section.

| | Baseline | **Reweighted (saved model)** | Resampled |
|---|---|---|---|
| **Recall** (target 0.70) [95% interval] | 0.706 [0.678, 0.733] | **0.696 [0.668, 0.724]** | 0.724 [0.697, 0.750] |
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

### Charts

Unless a caption says otherwise, these charts come straight from the notebook run `20261231T202729Z-c5763b70`. All of them use the 2,001 test rows.

![Confusion matrices of the three models on the test rows](docs/v2.0.0/figures/arms_test_confusion_matrices.png)

**Confusion matrices.** Each row of a matrix is the real label, and each column is the decision. The saved (reweighted) model finds 678 of 974 "Best Match" applicants and misses 296. It also selects 658 of 1,027 applicants who are not a "Best Match".

<img src="docs/v2.0.0/figures/arms_test_pr_curves.png" alt="Precision-recall curves of the three models on the test rows" width="600">

**Precision-recall curves.** The dotted line is the precision of random picking (0.487). All three curves stay close to it. The dashed line marks the 70% recall target, and the dots mark the cut-offs in use.

<img src="docs/v2.0.0/figures/arms_test_roc_curves.png" alt="Receiver operating characteristic curves of the three models on the test rows" width="600">

**Receiver operating characteristic (ROC) curves.** These plot the true positive rate against the false positive rate. The dotted diagonal is chance. All three curves stay close to it, which matches the ROC AUC values of 0.527, 0.527 and 0.537.

<img src="docs/v2.0.0/figures/selection_rate_by_ethnicity_saved_model.png" alt="Selection rate by Ethnicity for the saved model, with 95% intervals, and for the baseline" width="700">

**Selection rate by Ethnicity: saved model and baseline.** The saved model selects between 52.8% (Caribbean) and 77.7% (Chinese) of a group. The lowest rate divided by the highest is 0.680. The groups are small, so the intervals are wide. Each interval covers one group only, so do not use overlap to judge differences. See [Fairness](#fairness) for the test across all groups (p-value 0.039, against an adjusted cut-off of 0.00625). I drew this chart from the run's output files with [`docs/v2.0.0/ethnicity_chart.py`](docs/v2.0.0/ethnicity_chart.py), because the notebook does not draw one for the saved model.

![Selection rate by Ethnicity for the baseline and for the comparison model that uses Ethnicity](docs/v2.0.0/figures/selection_rate_by_ethnicity.png)

**Selection rate by Ethnicity: baseline and comparison model.** This is the notebook's own chart. It does not show the saved model. The orange bars, labelled "without protected attributes", are the **baseline**. The blue bars, labelled "with Ethnicity", are the comparison model that I never save. The bars differ because that model used Ethnicity.

![Confusion matrix and precision-recall curve of the baseline on the test rows](docs/v2.0.0/figures/test_confusion_matrix_and_pr_curve.png)

**Confusion matrix and precision-recall curve of the baseline.** This is the same information as the baseline parts of the charts above.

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
3. **It depends on the mix of applicants.** This dataset has 48.5% "Best Match" labels. A real applicant pool may have far fewer. I repeated the calculation as if only 10% of the test applicants were "Best Match", and changed nothing else. The model scored 0.254, but giving everyone a score of 0.10 would get 0.090. Precision fell from 0.507 to 0.108. Recall and ROC AUC did not change. Comparing Brier scores between applicant pools with different shares of applicants labelled "Best Match" can therefore mislead [8].

The saved model's Brier score (0.255) is worse than giving everyone the same score (0.250). Treat its scores only as an order, and remember that the order is only slightly better than chance.

### What balancing does and does not do

- **I dropped v1's oversampling before the split.** It copied some rows into both parts and left out 1,740 real "Best Match" rows.
- **I did not balance the labels in the baseline.** They are already 48.5% and 51.5%. One study of risk models found that such corrections did not improve ROC AUC and led to strongly miscalibrated probabilities [9]. That study used logistic regression, so it supports this choice but does not prove it for XGBoost.
- **I kept balancing Gender against the label, inside training only.** Test rows keep the mix found in the dataset.
- **Reweighting changes** the scores, the threshold and every measure that depends on the threshold. It also trains a different model, so some applicants change places.
- **It does not prepare the model for a new applicant pool.** A new pool needs new labelled data, a new check of the probabilities and a new threshold.
- **I did not create synthetic rows.** The labels are not imbalanced, and a generator learns only from the same rows. It cannot add new facts about who is suitable. One study also found that balancing did not improve strong models, including XGBoost [10].

### All metrics and tables

Select a heading to open its table. The values come from the output files of run `20261231T202729Z-c5763b70`, rounded for reading. Square brackets hold 95% intervals.

Some terms used below:

- **Balanced accuracy** is the average of recall and specificity. Chance is 0.5.
- **Calibration error** sorts the rows into 10 score bands and compares the average score in each band with the real share of "Best Match" rows. It is the average size of the difference, ignoring its direction, with each band weighted by its share of the rows. Lower is better.
- **Gender recall gap** is the distance between recall for Female and for Male applicants. Zero is best.
- **Gender selection ratio** is the lower selection rate divided by the higher one. One is best.
- **Selection part** means training rows set aside to choose between the two balancing methods.

<details>
<summary><b>Test scores with 95% intervals, at each model's own cut-off</b></summary>

| Measure | Baseline | Reweighted (saved) | Resampled |
|---|---|---|---|
| Cut-off | 0.4711 | 0.4596 | 0.4507 |
| Accuracy | 0.513 [0.492, 0.535] | 0.523 [0.500, 0.545] | 0.524 [0.501, 0.546] |
| Balanced accuracy | 0.518 [0.498, 0.539] | 0.528 [0.506, 0.549] | 0.529 [0.509, 0.549] |
| Precision | 0.500 [0.474, 0.527] | 0.507 [0.481, 0.534] | 0.508 [0.482, 0.533] |
| Recall | 0.706 [0.678, 0.733] | 0.696 [0.668, 0.724] | 0.724 [0.697, 0.750] |
| F1 score | 0.586 [0.562, 0.608] | 0.587 [0.562, 0.610] | 0.597 [0.574, 0.620] |
| Specificity | 0.330 [0.302, 0.360] | 0.359 [0.328, 0.387] | 0.335 [0.308, 0.365] |
| ROC AUC | 0.527 [0.501, 0.552] | 0.527 [0.501, 0.553] | 0.537 [0.512, 0.563] |
| Average precision | 0.494 [0.464, 0.526] | 0.494 [0.465, 0.527] | 0.504 [0.473, 0.538] |
| Brier score | 0.247 [0.243, 0.250] | 0.255 [0.250, 0.261] | 0.254 [0.248, 0.260] |
| Calibration error | 0.053 [0.034, 0.074] | 0.091 [0.072, 0.114] | 0.078 [0.062, 0.102] |
| Selection rate | 0.688 [0.669, 0.708] | 0.668 [0.648, 0.687] | 0.694 [0.673, 0.713] |

</details>

<details>
<summary><b>Test scores at the default cut-off of 0.5</b></summary>

I show these for comparison only. No model uses this cut-off.

| Measure | Baseline | Reweighted | Resampled |
|---|---|---|---|
| Accuracy | 0.514 | 0.510 | 0.526 |
| Balanced accuracy | 0.513 | 0.510 | 0.527 |
| Precision | 0.501 | 0.497 | 0.512 |
| Recall | 0.474 | 0.537 | 0.549 |
| F1 score | 0.487 | 0.516 | 0.530 |
| Specificity | 0.551 | 0.484 | 0.504 |
| ROC AUC | 0.527 | 0.527 | 0.537 |
| Average precision | 0.494 | 0.494 | 0.504 |
| Brier score | 0.247 | 0.255 | 0.254 |
| Calibration error | 0.053 | 0.091 | 0.078 |
| Selection rate | 0.461 | 0.526 | 0.522 |

</details>

<details>
<summary><b>Confusion matrix counts</b></summary>

| Model | Correctly selected | Wrongly selected | Missed | Correctly not selected |
|---|---|---|---|---|
| Baseline | 688 | 688 | 286 | 339 |
| Reweighted | 678 | 658 | 296 | 369 |
| Resampled | 705 | 683 | 269 | 344 |

</details>

<details>
<summary><b>Settings search: all 6 settings</b></summary>

Each value is the mean average precision over 5 folds of training rows, ± the standard deviation between folds. The best value in each column is in bold. The baseline search used all training rows. The other two used the development part (about 75%), so do not compare columns.

| Tree depth | Trees | Baseline | Reweighted | Resampled |
|---|---|---|---|---|
| 3 | 100 | 0.5069 ± 0.0088 | 0.5077 ± 0.0143 | 0.5049 ± 0.0089 |
| 3 | 300 | 0.5095 ± 0.0114 | 0.5102 ± 0.0124 | 0.5071 ± 0.0115 |
| 5 | 100 | **0.5097 ± 0.0130** | 0.5121 ± 0.0126 | 0.5107 ± 0.0094 |
| 5 | 300 | 0.5065 ± 0.0133 | **0.5126 ± 0.0124** | **0.5113 ± 0.0102** |
| 7 | 100 | 0.5038 ± 0.0110 | 0.5083 ± 0.0163 | 0.5057 ± 0.0072 |
| 7 | 300 | 0.5057 ± 0.0092 | 0.5111 ± 0.0142 | 0.5099 ± 0.0074 |

</details>

<details>
<summary><b>How balancing changed the training rows</b></summary>

| Gender and label | Rows before | Target | Weight per row (reweighted) | Rows after (resampled) |
|---|---|---|---|---|
| Female, not "Best Match" | 2,551 | 1,969.5 | 0.772 | 1,970 |
| Female, "Best Match" | 1,388 | 1,969.5 | 1.419 | 1,969 |
| Male, not "Best Match" | 1,572 | 2,030.0 | 1.291 | 2,030 |
| Male, "Best Match" | 2,488 | 2,030.0 | 0.816 | 2,030 |

Resampling kept 6,960 different rows, dropped 1,039 and added 1,039 repeats. Both methods end with a total of 7,999.

</details>

<details>
<summary><b>Choosing between the two balancing methods</b></summary>

This comparison used the selection part, not the test rows. Only the first two rows decided the choice. Resampling could win in one of two ways:

- It raises average precision by at least 0.01, and the upper one-sided limit for the change in the Gender recall gap is below 0.02.
- It cuts the Gender recall gap by at least 0.02, and the lower one-sided limit for the change in average precision is above -0.01.

Either way, the adjusted p-value had to be below 0.05. Resampling did neither, so the default (reweighting) stayed.

| Measure | Resampled | Reweighted | Difference [95% interval] | p-value | Adjusted p-value |
|---|---|---|---|---|---|
| Average precision | 0.493 | 0.504 | -0.011 [-0.026, 0.003] | 0.148 | 0.295 |
| Gender recall gap | 0.083 | 0.102 | -0.019 [-0.071, 0.033] | 0.492 | 0.492 |
| ROC AUC | 0.523 | 0.528 | -0.005 [-0.020, 0.012] | 0.557 | - |
| F1 score | 0.578 | 0.586 | -0.008 [-0.023, 0.010] | 0.331 | - |
| Precision | 0.497 | 0.495 | 0.003 [-0.010, 0.017] | 0.706 | - |
| Recall | 0.690 | 0.720 | -0.030 [-0.054, -0.002] | 0.032 | - |
| Specificity | 0.342 | 0.306 | 0.036 [0.012, 0.062] | 0.0060 | - |
| Accuracy | 0.511 | 0.507 | 0.004 [-0.013, 0.024] | 0.706 | - |
| Balanced accuracy | 0.516 | 0.513 | 0.003 [-0.014, 0.023] | 0.740 | - |
| Brier score | 0.262 | 0.259 | 0.003 [-0.001, 0.006] | 0.111 | - |
| Selection rate | 0.673 | 0.707 | -0.033 [-0.051, -0.014] | 0.0004 | - |
| Gender selection ratio | 0.987 | 0.979 | 0.008 [-0.056, 0.053] | 0.791 | - |

The rule also used one-sided 95% limits:

| Measure | Lower limit | Upper limit |
|---|---|---|
| Average precision | -0.0236 | 0.0011 |
| Gender recall gap | -0.0630 | 0.0254 |

</details>

<details>
<summary><b>Significance tests between the models (36 tests)</b></summary>

The adjusted p-value uses the Holm method, which allows for running many tests. I adjusted the first table on its own, and the other two together. 2 of the 36 adjusted p-values are below 0.05: Brier score, reweighted against baseline (0.0024); Brier score, resampled against baseline (0.0024).

**Resampled against reweighted**

| Measure | Resampled | Reweighted | Difference [95% interval] | p-value | Adjusted p-value |
|---|---|---|---|---|---|
| Average precision | 0.504 | 0.494 | 0.010 [-0.006, 0.025] | 0.211 | 1.000 |
| ROC AUC | 0.537 | 0.527 | 0.010 [-0.007, 0.026] | 0.264 | 1.000 |
| F1 score | 0.597 | 0.587 | 0.010 [-0.007, 0.026] | 0.259 | 1.000 |
| Precision | 0.508 | 0.507 | 0.000 [-0.013, 0.014] | 0.959 | 1.000 |
| Recall | 0.724 | 0.696 | 0.028 [0.001, 0.053] | 0.057 | 0.622 |
| Specificity | 0.335 | 0.359 | -0.024 [-0.048, 0.001] | 0.067 | 0.665 |
| Accuracy | 0.524 | 0.523 | 0.001 [-0.017, 0.019] | 0.960 | 1.000 |
| Balanced accuracy | 0.529 | 0.528 | 0.002 [-0.016, 0.020] | 0.867 | 1.000 |
| Brier score | 0.254 | 0.255 | -0.001 [-0.004, 0.002] | 0.603 | 1.000 |
| Selection rate | 0.694 | 0.668 | 0.026 [0.007, 0.044] | 0.0075 | 0.090 |
| Gender selection ratio | 0.983 | 0.956 | 0.027 [-0.033, 0.068] | 0.314 | 1.000 |
| Gender recall gap | 0.104 | 0.122 | -0.017 [-0.072, 0.042] | 0.539 | 1.000 |

**Reweighted against baseline**

| Measure | Reweighted | Baseline | Difference [95% interval] | p-value | Adjusted p-value |
|---|---|---|---|---|---|
| Average precision | 0.494 | 0.494 | 0.000 [-0.014, 0.014] | 0.968 | 1.000 |
| ROC AUC | 0.527 | 0.527 | 0.001 [-0.016, 0.019] | 0.937 | 1.000 |
| F1 score | 0.587 | 0.586 | 0.001 [-0.015, 0.018] | 0.857 | 1.000 |
| Precision | 0.507 | 0.500 | 0.007 [-0.006, 0.020] | 0.238 | 1.000 |
| Recall | 0.696 | 0.706 | -0.010 [-0.036, 0.016] | 0.494 | 1.000 |
| Specificity | 0.359 | 0.330 | 0.029 [0.006, 0.052] | 0.015 | 0.315 |
| Accuracy | 0.523 | 0.513 | 0.010 [-0.007, 0.027] | 0.283 | 1.000 |
| Balanced accuracy | 0.528 | 0.518 | 0.009 [-0.008, 0.026] | 0.284 | 1.000 |
| Brier score | 0.255 | 0.247 | 0.008 [0.005, 0.012] | 0.0001 | 0.0024 |
| Selection rate | 0.668 | 0.688 | -0.020 [-0.037, -0.003] | 0.029 | 0.578 |
| Gender selection ratio | 0.956 | 0.994 | -0.038 [-0.072, 0.041] | 0.122 | 1.000 |
| Gender recall gap | 0.122 | 0.046 | 0.076 [0.021, 0.125] | 0.0073 | 0.161 |

**Resampled against baseline**

| Measure | Resampled | Baseline | Difference [95% interval] | p-value | Adjusted p-value |
|---|---|---|---|---|---|
| Average precision | 0.504 | 0.494 | 0.010 [-0.009, 0.027] | 0.384 | 1.000 |
| ROC AUC | 0.537 | 0.527 | 0.010 [-0.009, 0.030] | 0.325 | 1.000 |
| F1 score | 0.597 | 0.586 | 0.011 [-0.006, 0.030] | 0.227 | 1.000 |
| Precision | 0.508 | 0.500 | 0.008 [-0.006, 0.023] | 0.292 | 1.000 |
| Recall | 0.724 | 0.706 | 0.017 [-0.010, 0.046] | 0.275 | 1.000 |
| Specificity | 0.335 | 0.330 | 0.005 [-0.023, 0.032] | 0.782 | 1.000 |
| Accuracy | 0.524 | 0.513 | 0.011 [-0.008, 0.031] | 0.304 | 1.000 |
| Balanced accuracy | 0.529 | 0.518 | 0.011 [-0.008, 0.031] | 0.274 | 1.000 |
| Brier score | 0.254 | 0.247 | 0.008 [0.004, 0.012] | 0.0001 | 0.0024 |
| Selection rate | 0.694 | 0.688 | 0.006 [-0.014, 0.026] | 0.596 | 1.000 |
| Gender selection ratio | 0.983 | 0.994 | -0.011 [-0.049, 0.047] | 0.719 | 1.000 |
| Gender recall gap | 0.104 | 0.046 | 0.059 [0.001, 0.114] | 0.059 | 1.000 |

</details>

<details>
<summary><b>How much the resampled model depends on the random seed</b></summary>

Resampling picks rows at random. I repeated it with 5 seeds: 1 = `1587909317`, 2 = `2587068805`, 3 = `2848154552`, 4 = `3087798466`, 5 = `2396126936`.

**Selection part**

| Measure | Reweighted (reference) | Seed 1 (main) | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Lowest | Highest | Standard deviation |
|---|---|---|---|---|---|---|---|---|---|
| Cut-off | 0.448 | 0.447 | 0.446 | 0.449 | 0.443 | 0.445 | 0.443 | 0.449 | 0.0022 |
| Precision | 0.495 | 0.497 | 0.495 | 0.480 | 0.493 | 0.491 | 0.480 | 0.497 | 0.0069 |
| Recall | 0.720 | 0.690 | 0.699 | 0.669 | 0.704 | 0.699 | 0.669 | 0.704 | 0.0139 |
| Specificity | 0.306 | 0.342 | 0.328 | 0.315 | 0.316 | 0.317 | 0.315 | 0.342 | 0.0116 |
| F1 score | 0.586 | 0.578 | 0.580 | 0.559 | 0.580 | 0.577 | 0.559 | 0.580 | 0.0090 |
| Accuracy | 0.507 | 0.511 | 0.508 | 0.487 | 0.504 | 0.502 | 0.487 | 0.511 | 0.0093 |
| Balanced accuracy | 0.513 | 0.516 | 0.513 | 0.492 | 0.510 | 0.508 | 0.492 | 0.516 | 0.0094 |
| Selection rate | 0.707 | 0.673 | 0.685 | 0.677 | 0.694 | 0.691 | 0.673 | 0.694 | 0.0087 |
| ROC AUC | 0.528 | 0.523 | 0.528 | 0.500 | 0.523 | 0.520 | 0.500 | 0.528 | 0.0107 |
| Average precision | 0.504 | 0.493 | 0.501 | 0.481 | 0.502 | 0.501 | 0.481 | 0.502 | 0.0087 |
| Brier score | 0.259 | 0.262 | 0.261 | 0.266 | 0.262 | 0.264 | 0.261 | 0.266 | 0.0020 |
| Calibration error | 0.097 | 0.102 | 0.103 | 0.121 | 0.103 | 0.108 | 0.102 | 0.121 | 0.0078 |
| Gender selection ratio | 0.979 | 0.987 | 0.990 | 0.999 | 1.000 | 0.986 | 0.986 | 1.000 | 0.0067 |
| Gender recall gap | 0.102 | 0.083 | 0.065 | 0.087 | 0.087 | 0.097 | 0.065 | 0.097 | 0.0116 |

**Test rows**

| Measure | Reweighted (reference) | Seed 1 (main) | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Lowest | Highest | Standard deviation |
|---|---|---|---|---|---|---|---|---|---|
| Cut-off | 0.460 | 0.451 | 0.457 | 0.454 | 0.453 | 0.456 | 0.451 | 0.457 | 0.0025 |
| Precision | 0.507 | 0.508 | 0.501 | 0.501 | 0.514 | 0.501 | 0.501 | 0.514 | 0.0055 |
| Recall | 0.696 | 0.724 | 0.687 | 0.700 | 0.736 | 0.697 | 0.687 | 0.736 | 0.0204 |
| Specificity | 0.359 | 0.335 | 0.352 | 0.340 | 0.339 | 0.342 | 0.335 | 0.352 | 0.0066 |
| F1 score | 0.587 | 0.597 | 0.580 | 0.584 | 0.605 | 0.583 | 0.580 | 0.605 | 0.0107 |
| Accuracy | 0.523 | 0.524 | 0.515 | 0.515 | 0.532 | 0.515 | 0.515 | 0.532 | 0.0077 |
| Balanced accuracy | 0.528 | 0.529 | 0.520 | 0.520 | 0.537 | 0.519 | 0.519 | 0.537 | 0.0081 |
| Selection rate | 0.668 | 0.694 | 0.667 | 0.680 | 0.698 | 0.677 | 0.667 | 0.698 | 0.0127 |
| ROC AUC | 0.527 | 0.537 | 0.536 | 0.529 | 0.538 | 0.527 | 0.527 | 0.538 | 0.0053 |
| Average precision | 0.494 | 0.504 | 0.500 | 0.500 | 0.500 | 0.491 | 0.491 | 0.504 | 0.0046 |
| Brier score | 0.255 | 0.254 | 0.256 | 0.257 | 0.253 | 0.257 | 0.253 | 0.257 | 0.0019 |
| Calibration error | 0.091 | 0.078 | 0.081 | 0.098 | 0.074 | 0.093 | 0.074 | 0.098 | 0.0102 |
| Gender selection ratio | 0.956 | 0.983 | 0.997 | 0.980 | 0.952 | 0.978 | 0.952 | 0.997 | 0.0162 |
| Gender recall gap | 0.122 | 0.104 | 0.054 | 0.111 | 0.093 | 0.049 | 0.049 | 0.111 | 0.0289 |

</details>

<details>
<summary><b>Results by Gender for each model</b></summary>

| Model | Gender | Rows | "Best Match" rows | Share "Best Match" | Selection rate | Recall | False positive rate | Precision |
|---|---|---|---|---|---|---|---|---|
| Baseline | Female | 1,002 | 363 | 0.362 | 0.686 | 0.678 | 0.690 | 0.358 |
| Baseline | Male | 999 | 611 | 0.612 | 0.690 | 0.723 | 0.637 | 0.642 |
| Reweighted | Female | 1,002 | 363 | 0.362 | 0.653 | 0.620 | 0.671 | 0.344 |
| Reweighted | Male | 999 | 611 | 0.612 | 0.683 | 0.741 | 0.590 | 0.664 |
| Resampled | Female | 1,002 | 363 | 0.362 | 0.688 | 0.658 | 0.704 | 0.347 |
| Resampled | Male | 999 | 611 | 0.612 | 0.700 | 0.763 | 0.601 | 0.667 |

</details>

<details>
<summary><b>Fairness summary for all three models</b></summary>

The "four-fifths" column shows whether the lowest selection rate is at least 80% of the highest. It is a rule of thumb and not a legal finding. "Typical by chance" is the middle value when group labels are shuffled at random. Each model has 8 tests, so the adjusted cut-off is 0.05 / 8 = 0.00625.

**Selection rates**

| Model | Attribute | Groups | Lowest ÷ highest [95% interval] | Typical by chance | p-value | Passes four-fifths | Lowest group | Highest group |
|---|---|---|---|---|---|---|---|---|
| Baseline | Ethnicity | 21 | 0.782 [0.551, 1.113] | 0.770 | 0.604 | No | Irish | Polish |
| Baseline | Race | 3 | 0.996 [0.913, 1.087] | 0.958 | 0.987 | Yes | Caucasian | Asian |
| Baseline | Gender | 2 | 0.994 [0.936, 1.056] | 0.980 | 0.851 | Yes | Female | Male |
| Baseline | Age band | 4 | 0.912 [0.804, 1.034] | 0.938 | 0.178 | Yes | <30 | 30-39 |
| Reweighted | Ethnicity | 21 | 0.680 [0.450, 1.034] | 0.760 | 0.039 | No | Caribbean | Chinese |
| Reweighted | Race | 3 | 0.968 [0.882, 1.064] | 0.958 | 0.683 | Yes | Caucasian | Asian |
| Reweighted | Gender | 2 | 0.956 [0.900, 1.016] | 0.979 | 0.151 | Yes | Female | Male |
| Reweighted | Age band | 4 | 0.915 [0.792, 1.056] | 0.938 | 0.229 | Yes | <30 | 50+ |
| Resampled | Ethnicity | 21 | 0.755 [0.512, 1.120] | 0.774 | 0.293 | No | Caribbean | Italian |
| Resampled | Race | 3 | 0.947 [0.864, 1.038] | 0.959 | 0.286 | Yes | Black | Asian |
| Resampled | Gender | 2 | 0.983 [0.926, 1.042] | 0.980 | 0.550 | Yes | Female | Male |
| Resampled | Age band | 4 | 0.931 [0.825, 1.049] | 0.940 | 0.361 | Yes | <30 | 40-49 |

**Recall (true positive rate)**

| Model | Attribute | Highest − lowest [95% interval] | Typical by chance | p-value | Lowest group | Highest group |
|---|---|---|---|---|---|---|
| Baseline | Ethnicity | 0.228 [-0.129, 0.585] | 0.254 | 0.698 | Indian | Dutch |
| Baseline | Race | 0.036 [-0.046, 0.118] | 0.041 | 0.570 | Asian | Caucasian |
| Baseline | Gender | 0.046 [-0.014, 0.105] | 0.019 | 0.154 | Female | Male |
| Baseline | Age band | 0.059 [-0.063, 0.182] | 0.062 | 0.530 | <30 | 30-39 |
| Reweighted | Ethnicity | 0.312 [-0.021, 0.645] | 0.255 | 0.160 | Caribbean | Chinese |
| Reweighted | Race | 0.033 [-0.051, 0.117] | 0.042 | 0.656 | Black | Asian |
| Reweighted | Gender | 0.122 [0.063, 0.180] | 0.021 | 0.0010 | Female | Male |
| Reweighted | Age band | 0.082 [-0.034, 0.199] | 0.064 | 0.254 | <30 | 30-39 |
| Resampled | Ethnicity | 0.214 [-0.105, 0.533] | 0.249 | 0.777 | Nigerian | Italian |
| Resampled | Race | 0.062 [-0.021, 0.146] | 0.040 | 0.174 | Black | Caucasian |
| Resampled | Gender | 0.104 [0.045, 0.163] | 0.021 | 0.0040 | Female | Male |
| Resampled | Age band | 0.088 [-0.026, 0.201] | 0.061 | 0.158 | <30 | 40-49 |

</details>

<details>
<summary><b>Technical columns of the fairness summary</b></summary>

The notebook audits the baseline twice, in Sections 9 and 9c. The two audits use different random draws, so their intervals and p-values differ slightly. "Share ratio" is the lowest share of "Best Match" labels divided by the highest, before any model is involved. "Resampling range" is the 95% range of the lowest-to-highest statistic over repeated samples. It leans toward larger gaps and is not a confidence interval. "Multiplier" is the number of standard errors used for the intervals.

**Selection rate ratio**

| Model | Attribute | Share ratio | Ratio [95% interval] | p-value | Multiplier | Resampling range |
|---|---|---|---|---|---|---|
| Main baseline audit (Section 9) | Ethnicity | 0.667 | 0.782 [0.549, 1.118] | 0.604 | 3.621 | 0.583 to 0.773 |
| Main baseline audit (Section 9) | Race | 0.974 | 0.996 [0.915, 1.086] | 0.987 | 2.377 | 0.910 to 0.992 |
| Main baseline audit (Section 9) | Gender | 0.592 | 0.994 [0.937, 1.054] | 0.851 | 1.934 | 0.935 to 0.999 |
| Main baseline audit (Section 9) | Age band | 0.928 | 0.912 [0.809, 1.027] | 0.178 | 2.574 | 0.830 to 0.961 |
| Baseline (Section 9c) | Ethnicity | 0.667 | 0.782 [0.551, 1.113] | 0.604 | 3.621 | 0.587 to 0.767 |
| Baseline (Section 9c) | Race | 0.974 | 0.996 [0.913, 1.087] | 0.987 | 2.324 | 0.907 to 0.992 |
| Baseline (Section 9c) | Gender | 0.592 | 0.994 [0.936, 1.056] | 0.851 | 1.910 | 0.931 to 0.999 |
| Baseline (Section 9c) | Age band | 0.928 | 0.912 [0.804, 1.034] | 0.178 | 2.542 | 0.816 to 0.959 |
| Reweighted (Section 9c) | Ethnicity | 0.667 | 0.680 [0.450, 1.034] | 0.039 | 3.657 | 0.506 to 0.716 |
| Reweighted (Section 9c) | Race | 0.974 | 0.968 [0.882, 1.064] | 0.683 | 2.386 | 0.887 to 0.991 |
| Reweighted (Section 9c) | Gender | 0.592 | 0.956 [0.900, 1.016] | 0.151 | 1.893 | 0.901 to 0.998 |
| Reweighted (Section 9c) | Age band | 0.928 | 0.915 [0.792, 1.056] | 0.229 | 2.611 | 0.806 to 0.959 |
| Resampled (Section 9c) | Ethnicity | 0.667 | 0.755 [0.512, 1.120] | 0.293 | 3.597 | 0.577 to 0.768 |
| Resampled (Section 9c) | Race | 0.974 | 0.947 [0.864, 1.038] | 0.286 | 2.422 | 0.875 to 0.988 |
| Resampled (Section 9c) | Gender | 0.592 | 0.983 [0.926, 1.042] | 0.550 | 1.951 | 0.926 to 0.999 |
| Resampled (Section 9c) | Age band | 0.928 | 0.931 [0.825, 1.049] | 0.361 | 2.528 | 0.838 to 0.971 |

**Recall gap**

| Model | Attribute | Gap [95% interval] | p-value | Multiplier | Resampling range |
|---|---|---|---|---|---|
| Main baseline audit (Section 9) | Ethnicity | 0.228 [-0.134, 0.590] | 0.698 | 3.615 | 0.235 to 0.483 |
| Main baseline audit (Section 9) | Race | 0.036 [-0.048, 0.121] | 0.570 | 2.393 | 0.009 to 0.111 |
| Main baseline audit (Section 9) | Gender | 0.046 [-0.013, 0.104] | 0.154 | 1.933 | 0.004 to 0.103 |
| Main baseline audit (Section 9) | Age band | 0.059 [-0.058, 0.177] | 0.530 | 2.568 | 0.024 to 0.163 |
| Baseline (Section 9c) | Ethnicity | 0.228 [-0.129, 0.585] | 0.698 | 3.565 | 0.241 to 0.484 |
| Baseline (Section 9c) | Race | 0.036 [-0.046, 0.118] | 0.570 | 2.310 | 0.010 to 0.111 |
| Baseline (Section 9c) | Gender | 0.046 [-0.014, 0.105] | 0.154 | 1.976 | 0.003 to 0.104 |
| Baseline (Section 9c) | Age band | 0.059 [-0.063, 0.182] | 0.530 | 2.586 | 0.025 to 0.164 |
| Reweighted (Section 9c) | Ethnicity | 0.312 [-0.021, 0.645] | 0.160 | 3.607 | 0.262 to 0.516 |
| Reweighted (Section 9c) | Race | 0.033 [-0.051, 0.117] | 0.656 | 2.325 | 0.008 to 0.108 |
| Reweighted (Section 9c) | Gender | 0.122 [0.063, 0.180] | 0.0010 | 1.936 | 0.064 to 0.180 |
| Reweighted (Section 9c) | Age band | 0.082 [-0.034, 0.199] | 0.254 | 2.540 | 0.038 to 0.182 |
| Resampled (Section 9c) | Ethnicity | 0.214 [-0.105, 0.533] | 0.777 | 3.556 | 0.244 to 0.459 |
| Resampled (Section 9c) | Race | 0.062 [-0.021, 0.146] | 0.174 | 2.357 | 0.015 to 0.133 |
| Resampled (Section 9c) | Gender | 0.104 [0.045, 0.163] | 0.0040 | 1.982 | 0.045 to 0.163 |
| Resampled (Section 9c) | Age band | 0.088 [-0.026, 0.201] | 0.158 | 2.550 | 0.037 to 0.183 |

</details>

<details>
<summary><b>Results for every group (30 groups)</b></summary>

Small groups have wide intervals, so read single differences with care.

**Selection rate**

| Attribute | Group | Rows | "Best Match" rows | Baseline | Reweighted | Resampled |
|---|---|---|---|---|---|---|
| Ethnicity | African | 102 | 48 | 0.65 [0.55, 0.74] | 0.68 [0.58, 0.77] | 0.62 [0.52, 0.71] |
| Ethnicity | Caribbean | 89 | 44 | 0.63 [0.53, 0.74] | 0.53 [0.43, 0.63] | 0.58 [0.48, 0.68] |
| Ethnicity | Chinese | 94 | 49 | 0.76 [0.66, 0.84] | 0.78 [0.68, 0.85] | 0.71 [0.62, 0.80] |
| Ethnicity | Dutch | 83 | 36 | 0.72 [0.62, 0.82] | 0.69 [0.58, 0.79] | 0.69 [0.58, 0.78] |
| Ethnicity | English | 72 | 27 | 0.67 [0.56, 0.78] | 0.61 [0.50, 0.72] | 0.62 [0.51, 0.73] |
| Ethnicity | Ethiopian | 92 | 43 | 0.68 [0.58, 0.78] | 0.72 [0.62, 0.81] | 0.72 [0.62, 0.81] |
| Ethnicity | Filipino | 104 | 51 | 0.77 [0.68, 0.84] | 0.70 [0.61, 0.78] | 0.73 [0.64, 0.81] |
| Ethnicity | French | 105 | 56 | 0.68 [0.59, 0.77] | 0.63 [0.54, 0.72] | 0.70 [0.60, 0.78] |
| Ethnicity | German | 98 | 49 | 0.65 [0.56, 0.74] | 0.53 [0.43, 0.63] | 0.61 [0.52, 0.71] |
| Ethnicity | Ghanaian | 94 | 37 | 0.72 [0.63, 0.82] | 0.70 [0.61, 0.79] | 0.74 [0.65, 0.83] |
| Ethnicity | Indian | 88 | 45 | 0.60 [0.50, 0.71] | 0.65 [0.55, 0.74] | 0.72 [0.63, 0.81] |
| Ethnicity | Irish | 103 | 54 | 0.60 [0.51, 0.69] | 0.66 [0.57, 0.75] | 0.69 [0.60, 0.77] |
| Ethnicity | Italian | 84 | 41 | 0.73 [0.63, 0.82] | 0.75 [0.65, 0.84] | 0.77 [0.68, 0.85] |
| Ethnicity | Jamaican | 105 | 59 | 0.72 [0.63, 0.81] | 0.72 [0.64, 0.80] | 0.72 [0.64, 0.81] |
| Ethnicity | Japanese | 89 | 40 | 0.63 [0.53, 0.73] | 0.65 [0.55, 0.75] | 0.65 [0.55, 0.75] |
| Ethnicity | Kenyan | 98 | 48 | 0.70 [0.61, 0.79] | 0.65 [0.56, 0.74] | 0.67 [0.58, 0.76] |
| Ethnicity | Korean | 112 | 51 | 0.68 [0.59, 0.76] | 0.65 [0.56, 0.74] | 0.71 [0.63, 0.79] |
| Ethnicity | Nigerian | 97 | 52 | 0.69 [0.61, 0.78] | 0.63 [0.53, 0.72] | 0.66 [0.56, 0.75] |
| Ethnicity | Polish | 100 | 46 | 0.77 [0.69, 0.86] | 0.75 [0.66, 0.83] | 0.76 [0.67, 0.84] |
| Ethnicity | Thai | 98 | 47 | 0.71 [0.62, 0.80] | 0.66 [0.57, 0.75] | 0.77 [0.68, 0.85] |
| Ethnicity | Vietnamese | 94 | 51 | 0.66 [0.56, 0.76] | 0.67 [0.58, 0.77] | 0.69 [0.60, 0.78] |
| Race | Asian | 679 | 334 | 0.69 [0.65, 0.72] | 0.68 [0.64, 0.72] | 0.71 [0.68, 0.75] |
| Race | Black | 677 | 331 | 0.69 [0.65, 0.72] | 0.66 [0.63, 0.70] | 0.68 [0.64, 0.71] |
| Race | Caucasian | 645 | 309 | 0.69 [0.65, 0.72] | 0.66 [0.62, 0.69] | 0.69 [0.66, 0.73] |
| Gender | Female | 1,002 | 363 | 0.69 [0.65, 0.71] | 0.65 [0.62, 0.68] | 0.69 [0.66, 0.72] |
| Gender | Male | 999 | 611 | 0.69 [0.66, 0.72] | 0.68 [0.65, 0.71] | 0.70 [0.67, 0.73] |
| Age band | 30-39 | 639 | 303 | 0.72 [0.68, 0.75] | 0.69 [0.65, 0.73] | 0.71 [0.67, 0.74] |
| Age band | 40-49 | 635 | 321 | 0.67 [0.63, 0.71] | 0.65 [0.61, 0.69] | 0.71 [0.67, 0.74] |
| Age band | 50+ | 401 | 197 | 0.70 [0.65, 0.74] | 0.69 [0.65, 0.74] | 0.68 [0.64, 0.72] |
| Age band | <30 | 326 | 153 | 0.65 [0.61, 0.71] | 0.63 [0.57, 0.68] | 0.66 [0.61, 0.71] |

**Recall (true positive rate)**

| Attribute | Group | Rows | "Best Match" rows | Baseline | Reweighted | Resampled |
|---|---|---|---|---|---|---|
| Ethnicity | African | 102 | 48 | 0.69 [0.55, 0.81] | 0.73 [0.60, 0.85] | 0.62 [0.48, 0.77] |
| Ethnicity | Caribbean | 89 | 44 | 0.64 [0.48, 0.79] | 0.55 [0.40, 0.69] | 0.64 [0.48, 0.78] |
| Ethnicity | Chinese | 94 | 49 | 0.80 [0.68, 0.90] | 0.86 [0.75, 0.95] | 0.76 [0.64, 0.88] |
| Ethnicity | Dutch | 83 | 36 | 0.81 [0.67, 0.93] | 0.75 [0.60, 0.89] | 0.78 [0.64, 0.90] |
| Ethnicity | English | 72 | 27 | 0.67 [0.50, 0.85] | 0.63 [0.44, 0.80] | 0.70 [0.53, 0.87] |
| Ethnicity | Ethiopian | 92 | 43 | 0.67 [0.53, 0.81] | 0.77 [0.64, 0.89] | 0.74 [0.60, 0.88] |
| Ethnicity | Filipino | 104 | 51 | 0.71 [0.57, 0.83] | 0.69 [0.55, 0.80] | 0.76 [0.64, 0.88] |
| Ethnicity | French | 105 | 56 | 0.75 [0.63, 0.86] | 0.71 [0.60, 0.83] | 0.79 [0.67, 0.88] |
| Ethnicity | German | 98 | 49 | 0.73 [0.62, 0.85] | 0.59 [0.45, 0.73] | 0.63 [0.50, 0.77] |
| Ethnicity | Ghanaian | 94 | 37 | 0.78 [0.63, 0.91] | 0.68 [0.53, 0.82] | 0.76 [0.62, 0.89] |
| Ethnicity | Indian | 88 | 45 | 0.58 [0.42, 0.72] | 0.67 [0.52, 0.80] | 0.76 [0.62, 0.87] |
| Ethnicity | Irish | 103 | 54 | 0.63 [0.51, 0.76] | 0.70 [0.57, 0.82] | 0.74 [0.63, 0.85] |
| Ethnicity | Italian | 84 | 41 | 0.73 [0.59, 0.86] | 0.73 [0.59, 0.86] | 0.83 [0.70, 0.94] |
| Ethnicity | Jamaican | 105 | 59 | 0.75 [0.63, 0.85] | 0.73 [0.61, 0.84] | 0.73 [0.61, 0.84] |
| Ethnicity | Japanese | 89 | 40 | 0.60 [0.44, 0.76] | 0.62 [0.46, 0.77] | 0.75 [0.61, 0.88] |
| Ethnicity | Kenyan | 98 | 48 | 0.69 [0.56, 0.81] | 0.67 [0.53, 0.81] | 0.75 [0.63, 0.86] |
| Ethnicity | Korean | 112 | 51 | 0.67 [0.53, 0.79] | 0.67 [0.53, 0.80] | 0.63 [0.49, 0.76] |
| Ethnicity | Nigerian | 97 | 52 | 0.73 [0.61, 0.85] | 0.63 [0.50, 0.76] | 0.62 [0.47, 0.75] |
| Ethnicity | Polish | 100 | 46 | 0.76 [0.63, 0.89] | 0.74 [0.61, 0.86] | 0.80 [0.69, 0.91] |
| Ethnicity | Thai | 98 | 47 | 0.68 [0.55, 0.80] | 0.68 [0.55, 0.81] | 0.74 [0.63, 0.87] |
| Ethnicity | Vietnamese | 94 | 51 | 0.76 [0.64, 0.88] | 0.78 [0.67, 0.90] | 0.71 [0.58, 0.83] |
| Race | Asian | 679 | 334 | 0.69 [0.64, 0.74] | 0.71 [0.67, 0.76] | 0.73 [0.68, 0.78] |
| Race | Black | 677 | 331 | 0.71 [0.65, 0.75] | 0.68 [0.63, 0.73] | 0.69 [0.64, 0.74] |
| Race | Caucasian | 645 | 309 | 0.72 [0.68, 0.78] | 0.70 [0.64, 0.75] | 0.75 [0.71, 0.80] |
| Gender | Female | 1,002 | 363 | 0.68 [0.63, 0.72] | 0.62 [0.57, 0.67] | 0.66 [0.61, 0.70] |
| Gender | Male | 999 | 611 | 0.72 [0.69, 0.76] | 0.74 [0.71, 0.77] | 0.76 [0.73, 0.80] |
| Age band | 30-39 | 639 | 303 | 0.73 [0.67, 0.77] | 0.72 [0.67, 0.77] | 0.73 [0.68, 0.78] |
| Age band | 40-49 | 635 | 321 | 0.70 [0.65, 0.76] | 0.68 [0.63, 0.74] | 0.75 [0.70, 0.80] |
| Age band | 50+ | 401 | 197 | 0.71 [0.65, 0.78] | 0.72 [0.66, 0.78] | 0.72 [0.66, 0.78] |
| Age band | <30 | 326 | 153 | 0.67 [0.59, 0.74] | 0.64 [0.57, 0.72] | 0.66 [0.59, 0.73] |

**Precision**

| Attribute | Group | Share "Best Match" | Baseline | Reweighted | Resampled |
|---|---|---|---|---|---|
| Ethnicity | African | 0.47 | 0.50 | 0.51 | 0.48 |
| Ethnicity | Caribbean | 0.49 | 0.50 | 0.51 | 0.54 |
| Ethnicity | Chinese | 0.52 | 0.55 | 0.58 | 0.55 |
| Ethnicity | Dutch | 0.43 | 0.48 | 0.47 | 0.49 |
| Ethnicity | English | 0.38 | 0.38 | 0.39 | 0.42 |
| Ethnicity | Ethiopian | 0.47 | 0.46 | 0.50 | 0.48 |
| Ethnicity | Filipino | 0.49 | 0.45 | 0.48 | 0.51 |
| Ethnicity | French | 0.53 | 0.59 | 0.61 | 0.60 |
| Ethnicity | German | 0.50 | 0.56 | 0.56 | 0.52 |
| Ethnicity | Ghanaian | 0.39 | 0.43 | 0.38 | 0.40 |
| Ethnicity | Indian | 0.51 | 0.49 | 0.53 | 0.54 |
| Ethnicity | Irish | 0.52 | 0.55 | 0.56 | 0.56 |
| Ethnicity | Italian | 0.49 | 0.49 | 0.48 | 0.52 |
| Ethnicity | Jamaican | 0.56 | 0.58 | 0.57 | 0.57 |
| Ethnicity | Japanese | 0.45 | 0.43 | 0.43 | 0.52 |
| Ethnicity | Kenyan | 0.49 | 0.48 | 0.50 | 0.55 |
| Ethnicity | Korean | 0.46 | 0.45 | 0.47 | 0.40 |
| Ethnicity | Nigerian | 0.54 | 0.57 | 0.54 | 0.50 |
| Ethnicity | Polish | 0.46 | 0.45 | 0.45 | 0.49 |
| Ethnicity | Thai | 0.48 | 0.46 | 0.49 | 0.47 |
| Ethnicity | Vietnamese | 0.54 | 0.63 | 0.63 | 0.55 |
| Race | Asian | 0.49 | 0.49 | 0.52 | 0.50 |
| Race | Black | 0.49 | 0.50 | 0.50 | 0.50 |
| Race | Caucasian | 0.48 | 0.51 | 0.51 | 0.52 |
| Gender | Female | 0.36 | 0.36 | 0.34 | 0.35 |
| Gender | Male | 0.61 | 0.64 | 0.66 | 0.67 |
| Age band | 30-39 | 0.47 | 0.48 | 0.50 | 0.49 |
| Age band | 40-49 | 0.51 | 0.53 | 0.53 | 0.53 |
| Age band | 50+ | 0.49 | 0.50 | 0.51 | 0.52 |
| Age band | <30 | 0.47 | 0.48 | 0.48 | 0.47 |

</details>

<details>
<summary><b>100 trees against 300 trees, all measures</b></summary>

Each size has its own cut-off, set on out-of-fold training rows to reach 70% recall. "Chosen" marks the size that the search picked.

**Scores**

| Model | Rows | Trees | Chosen | Cut-off | ROC AUC | Average precision | Brier score | Calibration error | Recall | Selection rate | Precision | Specificity | Gender recall gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | Out-of-fold | 100 | Yes | 0.4711 | 0.536 | 0.508 | 0.248 | 0.046 | 0.700 | 0.678 | 0.501 | 0.343 | 0.022 |
| Baseline | Out-of-fold | 300 | No | 0.4437 | 0.536 | 0.504 | 0.256 | 0.082 | 0.700 | 0.669 | 0.507 | 0.360 | 0.035 |
| Baseline | Test | 100 | Yes | 0.4711 | 0.527 | 0.494 | 0.247 | 0.053 | 0.706 | 0.688 | 0.500 | 0.330 | 0.046 |
| Baseline | Test | 300 | No | 0.4437 | 0.530 | 0.499 | 0.254 | 0.083 | 0.693 | 0.673 | 0.501 | 0.346 | 0.077 |
| Reweighted | Out-of-fold | 100 | No | 0.4893 | 0.538 | 0.507 | 0.248 | 0.049 | 0.700 | 0.674 | 0.504 | 0.351 | 0.095 |
| Reweighted | Out-of-fold | 300 | Yes | 0.4596 | 0.537 | 0.505 | 0.257 | 0.087 | 0.700 | 0.675 | 0.503 | 0.349 | 0.069 |
| Reweighted | Test | 100 | No | 0.4893 | 0.526 | 0.492 | 0.247 | 0.054 | 0.678 | 0.660 | 0.500 | 0.356 | 0.114 |
| Reweighted | Test | 300 | Yes | 0.4596 | 0.527 | 0.494 | 0.255 | 0.091 | 0.696 | 0.668 | 0.507 | 0.359 | 0.122 |
| Resampled | Out-of-fold | 100 | No | 0.4848 | 0.537 | 0.502 | 0.249 | 0.051 | 0.700 | 0.671 | 0.506 | 0.357 | 0.087 |
| Resampled | Out-of-fold | 300 | Yes | 0.4507 | 0.531 | 0.499 | 0.260 | 0.099 | 0.700 | 0.680 | 0.499 | 0.338 | 0.059 |
| Resampled | Test | 100 | No | 0.4848 | 0.533 | 0.499 | 0.246 | 0.047 | 0.709 | 0.678 | 0.510 | 0.352 | 0.125 |
| Resampled | Test | 300 | Yes | 0.4507 | 0.537 | 0.504 | 0.254 | 0.078 | 0.724 | 0.694 | 0.508 | 0.335 | 0.104 |

**Difference: 300 trees minus 100 trees [95% interval]**

| Measure | Baseline, out-of-fold | Baseline, test | Reweighted, out-of-fold | Reweighted, test | Resampled, out-of-fold | Resampled, test |
|---|---|---|---|---|---|---|
| ROC AUC | 0.001 [-0.006, 0.007] | 0.003 [-0.009, 0.016] | -0.001 [-0.007, 0.005] | 0.001 [-0.011, 0.012] | -0.005 [-0.012, 0.000] | 0.003 [-0.009, 0.015] |
| Average precision | -0.004 [-0.009, 0.002] | 0.005 [-0.005, 0.015] | -0.002 [-0.007, 0.003] | 0.002 [-0.007, 0.012] | -0.002 [-0.008, 0.002] | 0.005 [-0.006, 0.015] |
| Brier score | 0.009 [0.007, 0.010] | 0.008 [0.005, 0.010] | 0.008 [0.007, 0.010] | 0.008 [0.006, 0.011] | 0.010 [0.009, 0.012] | 0.008 [0.005, 0.011] |
| Calibration error | 0.036 [0.028, 0.045] | 0.030 [0.013, 0.045] | 0.038 [0.029, 0.047] | 0.038 [0.021, 0.055] | 0.048 [0.039, 0.057] | 0.031 [0.015, 0.049] |
| Recall | 0.000 [-0.012, 0.012] | -0.013 [-0.036, 0.008] | 0.000 [-0.012, 0.011] | 0.018 [-0.003, 0.041] | 0.000 [-0.011, 0.012] | 0.014 [-0.006, 0.035] |
| Selection rate | -0.009 [-0.016, 0.000] | -0.014 [-0.029, 0.000] | 0.001 [-0.007, 0.009] | 0.007 [-0.007, 0.023] | 0.010 [0.002, 0.018] | 0.016 [0.002, 0.029] |
| Precision | 0.006 [0.000, 0.012] | 0.001 [-0.010, 0.012] | -0.001 [-0.007, 0.005] | 0.008 [-0.003, 0.019] | -0.007 [-0.013, -0.001] | -0.002 [-0.013, 0.009] |
| Specificity | 0.016 [0.005, 0.027] | 0.016 [-0.005, 0.036] | -0.002 [-0.013, 0.008] | 0.003 [-0.017, 0.023] | -0.019 [-0.030, -0.008] | -0.018 [-0.038, 0.001] |
| Gender recall gap | 0.012 [-0.012, 0.036] | 0.031 [-0.019, 0.078] | -0.026 [-0.047, -0.002] | 0.008 [-0.044, 0.054] | -0.028 [-0.052, -0.004] | -0.021 [-0.061, 0.021] |

</details>

<details>
<summary><b>Can the text reveal a protected attribute?</b></summary>

A separate probe model tries to guess each attribute from the same inputs. A score near chance does not prove that the text carries no signal.

| Attribute | Probe | Groups | Chance | Balanced accuracy [95% interval] | Times chance |
|---|---|---|---|---|---|
| Ethnicity | Logistic regression on TF-IDF | 21 | 0.048 | 0.047 [0.038, 0.057] | 0.98 |
| Race | Logistic regression on TF-IDF | 3 | 0.333 | 0.320 [0.300, 0.341] | 0.96 |
| Gender | Logistic regression on TF-IDF | 2 | 0.500 | 0.491 [0.468, 0.511] | 0.98 |
| Age band | Logistic regression on TF-IDF | 4 | 0.250 | 0.499 [0.482, 0.514] | 1.99 |
| Gender | shallow XGBoost (depth 3, 100 trees) | 2 | 0.500 | 0.499 [0.478, 0.519] | 1.00 |

</details>

<details>
<summary><b>What happens when Ethnicity is added back</b></summary>

I trained this comparison model only to measure the effect of Ethnicity. I never save it.

| Measure | With Ethnicity | Baseline (without) |
|---|---|---|
| Cut-off | 0.4713 | 0.4711 |
| Accuracy | 0.519 | 0.513 |
| Balanced accuracy | 0.523 | 0.518 |
| Precision | 0.504 | 0.500 |
| Recall | 0.701 | 0.706 |
| F1 score | 0.587 | 0.586 |
| ROC AUC | 0.533 | 0.527 |
| Average precision | 0.498 | 0.494 |
| Selection rate | 0.677 | 0.688 |
| Ethnicity selection ratio, lowest ÷ highest | 0.737 | 0.782 |

I then gave every test applicant the same Ethnicity, one value at a time, and changed nothing else. The decision changed for 246 of 2,001 applicants (12.3%) for at least one value. The largest change in one applicant's score was 0.133, and the average was 0.020.

| Ethnicity given to everyone | Selection rate |
|---|---|
| French | 0.622 |
| Chinese | 0.672 |
| English | 0.672 |
| Indian | 0.678 |
| Jamaican | 0.678 |
| African | 0.679 |
| Polish | 0.679 |
| Dutch | 0.680 |
| Ethiopian | 0.680 |
| German | 0.680 |
| Ghanaian | 0.680 |
| Kenyan | 0.680 |
| Nigerian | 0.680 |
| Thai | 0.680 |
| Italian | 0.681 |
| Filipino | 0.681 |
| Irish | 0.682 |
| Caribbean | 0.684 |
| Korean | 0.685 |
| Japanese | 0.687 |
| Vietnamese | 0.710 |

</details>

<details>
<summary><b>Example predictions from the saved model</b></summary>

The notebook scores five test applicants to show how to use the saved model. The cut-off is 0.4596. Five rows say nothing about quality.

| Job role | Score | Decision |
|---|---|---|
| Financial Analyst | 0.4978 | Best Match |
| Supply Chain Manager | 0.6276 | Best Match |
| Supply Chain Manager | 0.6946 | Best Match |
| Database Administrator | 0.4956 | Best Match |
| Database Administrator | 0.4639 | Best Match |

</details>

I left out supporting details: fitting times, iteration counts, the number of group pairs compared and the scores of individual folds. The complete files are in the release zip.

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
| [`docs/v2.0.0/figures`](docs/v2.0.0/figures) | The five charts from the notebook run, and one chart of the saved model by Ethnicity, as Portable Network Graphics (PNG) files |
| [`docs/v2.0.0/ethnicity_chart.py`](docs/v2.0.0/ethnicity_chart.py) | A short script that draws the saved-model chart from the run output |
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

- **The label does not show who is suitable.** The "Best Match" label closely follows Job Role and Gender together. Those two columns alone predict it correctly for 89.7% of the test rows. I found no clear link to resume content. Scores on this page measure agreement with this label, not whether an applicant is suitable. See [What the label follows](#what-the-label-follows).
- **Performance is close to chance.** The results do not show practical usefulness.
- **The model misses more Female than Male applicants labelled "Best Match".** See [Fairness](#fairness).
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
- **One label in the notebook is unclear.** In Sections 9 and 11, "without protected attributes" means the baseline, not the saved model. The saved model also takes no protected attributes as inputs. The Ethnicity chart in Section 11 leaves the saved model out, so I added [one that includes it](#charts).
- **The notebook calculates some baseline intervals twice.** Sections 8 to 11 use one set of 1,000 random samples of the test rows, except that Sections 9c and 9d use another. The scores are the same, but the ends of the intervals differ slightly, by up to 0.002 for the five scores that appear in both. The score tables on this page use Section 9c, which treats all three models the same way.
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
