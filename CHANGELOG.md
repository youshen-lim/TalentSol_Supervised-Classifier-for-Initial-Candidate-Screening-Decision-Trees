# Changelog

## Version 2.0.0 (v2.0.0), December 2026: changes from version 1 (v1)

"v1" means the original notebook at tag `v1.0`. That notebook has not changed. Each entry gives what v1 did, what v2.0.0 does, why, and what the change costs. Section numbers refer to the v2.0.0 notebook. Evidence file names refer to the run output that belongs to the v2.0.0 GitHub release, not to files on `main`.

**The main idea.** v1 asked "which of 16 models scores best?" but its test rows included copies of its training rows. v2.0.0 asks a narrower question: "how well does one decision tree-based model work on rows it has not seen, and how does it treat different groups?" It sets up the data to support a trustworthy answer.

**Metric of choice.** Recall is still the priority, with the same target of at least 70%, because missing a suitable applicant is the costlier mistake at first screening. As in v1, recall sets the cut-off rather than choosing the settings. One thing changed: v2.0.0 chooses settings by average precision instead of the area under the receiver operating characteristic curve (ROC AUC) (C3).

### A. Data

| # | v1 | v2.0.0 | Why | Trade-off |
|---|---|---|---|---|
| A1 | Read the comma-separated values (CSV) file from a fixed Google Colab path | Finds it in Colab or on Google Drive, or asks for an upload (Section 2) | Works without editing the code | More setup code |
| A2 | Printed summaries and checked for missing values | Stops if any of the nine expected columns or any value is missing. Records the row count and the file's 256-bit Secure Hash Algorithm (SHA-256) value | Ties the results to one exact file | Does not check whether the content is correct |
| A3 | Created an applicant identifier, then dropped it with the name | Drops the name and creates no identifier | The identifier had no use | None |
| A4 | Kept **Ethnicity** as a scoring input | Never uses Ethnicity, Race, Gender or Age as scoring inputs | A screening model must not score people on a protected characteristic | Removing a column does not remove its signal from the text (see E5) |
| A5 | Dropped Age, Gender and Race and never used them again | Keeps them beside the data for the audit. Gender also sets training weights (see D) | You cannot measure group differences without knowing the groups | Training needs careful handling of protected data |
| A6 | Split Race on "/" into Race1 and Race2, then dropped both | Keeps the second label as one audit value | In this dataset the two parts name the same group, so they are not two races | Relies on how this dataset writes Race |
| A7 | Dropped Age | Groups Age into under 30, 30-39, 40-49 and 50+ for the audit only | Group rates need groups | Hides differences inside a band |

### B. Split, balance and leakage

| # | v1 | v2.0.0 | Why | Trade-off |
|---|---|---|---|---|
| B1 | Held out 20% of the rows, but drew them **after** oversampling. 57.8% of the "Best Match" test rows, and 28.9% of all test rows, were copies of training rows | Splits the data into 7,999 training and 2,001 test rows before any modeling (Section 4) | A test set must hold only rows the model has never seen | One split has some luck in it |
| B2 | Rows with the same content could be in any fold | Rows with identical inputs share a `group_id`, and a group never crosses a split or a fold | An exact copy in training would give away the answer | Similar but not identical text can still cross |
| B3 | Oversampled "Best Match" from 4,850 to 5,150 rows with replacement, before the split | No oversampling before the split. The baseline uses no class weights | The classes were already 48.5% / 51.5%. Oversampling repeated some rows and dropped 1,740 real ones | None for this dataset. A dataset with a rare class may need weights |
| B4 | Saved the oversampled training CSV in the repository | Does not produce the file. I moved the old file to `docs/v1.0/` | It is not a faithful copy of the data, and v2.0.0 does not use it | Kept for the record only, in `docs/v1.0/` and at tag `v1.0` |
| B5 | Did not check for repeated content | Reports rows with identical inputs (8), groups with conflicting labels (1), and test resumes that also appear in training with another job (0) | Shows how clean the split is | Finds exact matches only |
| B6 | Did not consider synthetic rows | Considers them and does not use them | The labels are not imbalanced. A generator learns only from the same rows, so it cannot add new facts about who is suitable | v2.0.0 does not test this choice |

### C. Features and models

| # | v1 | v2.0.0 | Why | Trade-off |
|---|---|---|---|---|
| C1 | Scaled the features before XGBoost | No scaler | Trees split on order, so they do not need scaling | None expected |
| C2 | Compared 16 models: five single trees and 11 ensembles | Keeps one family, HashingVectorizer with XGBoost, in three versions: baseline, reweighted and resampled | XGBoost was v1's saved model. The v1 scores cannot rank the 16 models, because the test rows were not independent | v2.0.0 does not test the other 15 on held-out rows. The README keeps v1's table as a record |
| C3 | Tuned XGBoost by ROC AUC over 64 settings. The notebook's printed message says 32, but six options with two values each make 64 | Chooses by average precision over six settings (Section 5) | Average precision looks at the top of the ranking, which matters when shortlisting. A smaller search has fewer chances to win by luck | Depends on the share of positives. Leaves more settings untested |
| C4 | Tried 50 or 100 trees with a depth of 3 or 5 | Tries 100 or 300 trees with a depth of 3, 5 or 7 | Tests whether a larger model finds more signal | The extra trees did not help. See "Number of trees" below |
| C5 | Used stratified 5-fold cross-validation on oversampled rows | Uses stratified and **grouped** 5-fold cross-validation on training rows only | Follows from B1 and B2 | None |
| C6 | Tuned row and column sampling and the minimum leaf weight | Fixes column sampling at 0.8 and keeps the defaults for the other two | Keeps the search small | Does not search these settings again |
| C7 | Did not check regularization or pruning separately | Before the full run, compared the baseline settings with 10 stronger regularization and pruning settings, on training rows only. None raised average precision, so the settings stayed unchanged | Tests a common remedy for overfitting without touching the test rows | Covers 10 settings only and used 100 trees |

**Number of trees.** The search chose 300 trees for the reweighted and resampled models and 100 for the baseline. For the reweighted model, the gain over 100 trees was 0.0005 in average precision, far below the spread between folds (0.012). After the run, I scored the saved model with only its first 100 trees. Moving from 100 to 300 trees raised ROC AUC on the training rows from 0.789 to 0.876. On the test rows it stayed at about 0.527, and the Brier score got worse, from 0.247 to 0.255. This is consistent with overfitting. I kept the 300 trees, because changing them after seeing test results would tune the model on its own test. Section 9d of the notebook compares 100 and 300 trees for all three models, on test rows and on out-of-fold training rows. In all six comparisons, the Brier score got worse by 0.008 to 0.010 and ROC AUC showed no clear change. `docs/v2.0.0/tree_count_check.py` repeats the check on the saved model.

### D. Balancing Gender against the label (new)

**Why I added it.** In this dataset, 61.3% of Male rows but only 35.4% of Female rows carry the label "Best Match". A model can learn that pattern through the text. This part tests whether correcting for it during training changes accuracy or the Gender gap.

| # | What v2.0.0 does | Why | Trade-off |
|---|---|---|---|
| D1 | **Reweighting:** each training row gets weight N_g / (2 × N_gy). N_g is the number of rows with that Gender. N_gy is the number with that Gender and label | Each Gender then has equal weight on each label. The method keeps every row and has no randomness | Rows in small cells count for more |
| D2 | **Resampling:** this method repeats or drops rows to reach the same balance | A fair comparison, because both methods aim at the same target | Adds randomness and loses some rows. Five seeds measure this |
| D3 | Both run inside each training fold only. They never change validation or test rows | Balancing before the split was one of v1's mistakes | This needs a custom wrapper with its own checks (Section 4b) |
| D4 | The pipeline receives Gender only during training. The saved file is a plain scikit-learn pipeline without the wrapper | Scoring an applicant never needs their Gender | Training is still sex-conscious, and its legal status in hiring is unresolved |
| D5 | A **rule I fixed before seeing any result** makes the choice. Reweighting is the default. To replace it, resampling must gain at least 0.01 average precision or cut the Gender gap by at least 0.02. Either improvement needs an adjusted probability value (p-value) below 0.05. Resampling must also not be worse on the other measure | Stops the choice from following the results | The margins are judgment calls |
| D6 | The choice uses a selection part of the training data (about 25%), not the test rows | Keeps the test rows independent | The two methods have fewer tuning rows than the baseline |

**Outcome.** Resampling met neither condition. Compared with reweighting, the difference was -0.011 in average precision (adjusted p-value 0.30) and -0.019 in the Gender gap (adjusted p-value 0.49). The notebook therefore saved the default, reweighting. This is not evidence that reweighting is better. The rule did not compare either method with the baseline. On the test rows, neither method reduced the Gender gap below the baseline's, and both appear to have widened it. The out-of-fold training rows point the same way: the gap was 0.022 for the baseline, 0.069 for reweighting and 0.060 for resampling.

### E. Evaluation and fairness

| # | v1 | v2.0.0 | Why | Trade-off |
|---|---|---|---|---|
| E1 | Scored all models on test rows that included copies of training rows | Scores all models on the same held-out rows (Sections 8 and 9c) | Makes the numbers meaningful | The scores are lower |
| E2 | Chose thresholds on out-of-fold scores, but copies of a row could fall in both the training and validation folds | Chooses the threshold on grouped out-of-fold training scores to reach 70% recall (Section 6) | A copied row makes a score look better than it is | Slightly optimistic, because the same folds chose the settings |
| E3 | Reported accuracy, precision, recall, F1 score (the harmonic mean of precision and recall) and ROC AUC | Adds the recall expected from random selection, balanced accuracy, specificity, average precision, Brier score, calibration error, selection rate and 95% intervals | Shows the cost of high recall and how uncertain each number is | More to read |
| E4 | Did not test fairness | Reports the selection rate ratio and true positive rate gap for four attributes. Adds simultaneous intervals and permutation tests (Section 9) | The lowest and highest of 21 groups look far apart by chance alone, so ordinary intervals would mislead | Low power for small groups. Not significant does not mean fair |
| E5 | Did not test proxies | A probe tries to predict each protected attribute from the text. A second probe repeats the test for Gender with XGBoost (Section 10) | Checks whether the text stands in for a removed column. It does, in part, for age | Simple probes can miss signals |
| E6 | Did not measure the effect of Ethnicity | Trains and compares a separate model with Ethnicity, but never saves it (Section 11) | Measures what v1's choice does. Changing only Ethnicity changed the decision for 246 of 2,001 test applicants (12.3%) | True for this model only |
| E7 | Compared methods by looking at the scores | Runs 36 paired tests with Holm adjustment for multiple tests (Section 9c) | Separates real differences from noise | Not significant does not mean equal |
| E8 | Did not mention a legal or policy benchmark | Compares each selection rate ratio with 0.80, the "four-fifths" benchmark, as a description only | It is a familiar reference point | It is not a legal test. The United States Equal Employment Opportunity Commission (EEOC) has approved removing it from its regulations. Check the current status |
| E9 | Used its test split to compare and select models | Uses the test rows for the audit, the proxy probe, the comparison with Ethnicity, the paired tests and the check on the number of trees. Two earlier runs, one quick and one full, also scored them | One held-out set serves the whole audit. None of these analyses tunes or chooses a model | Many looks at the same rows weaken broad conclusions |

**Outcome.** The saved model finds 62.0% of Female and 74.1% of Male "Best Match" applicants. This gap passes the adjusted cut-off of 0.00625 (p-value 0.001). The other seven fairness tests do not.

### F. Saved files and engineering

| # | v1 | v2.0.0 | Why | Trade-off |
|---|---|---|---|---|
| F1 | `best_performing_model_pipeline.joblib`, which needs an Ethnicity column | `model/dt_talentsol_xgb_no_protected_attributes.joblib`, which takes three inputs. I moved the old file to `docs/v1.0/` | The old model should not be the one people find first | Code written for v1 will not work. This is why the major version changed |
| F2 | Gave the threshold (0.5027) in the README only | Keeps the threshold in `dt_decision_threshold.json`, with the model's SHA-256 value | Checking the hash shows if the model and threshold do not belong together | Two files must stay together |
| F3 | The save cell skipped saving in the recorded run, and I committed the model file separately | The notebook saves the model, reloads both files and scores five training rows (Sections 12 and 13) | Links the published model to the recorded run | None |
| F4 | Had no model card | Adds `dt_model_card.json` with settings, evidence, results and limits | One place to check any claim | Long |
| F5 | Saved files to the session | Creates one folder per run on Google Drive. Writes each file under a temporary name, then renames it and lists it in a manifest with its SHA-256 value. The last cell zips the folder and unmounts Drive. On Colab, the run stops at the start if Drive is not available | A Colab disconnect does not lose finished work, and you can verify the results | More code |
| F6 | Printed messages when a check failed, and continued | Stops the run when a built-in check of the balancing, metrics, tests or decision rule fails | This exposes calculation errors and broken input or output contracts | Not a full test suite |
| F7 | Cells depended on earlier session state | The recorded run executed all 28 code cells from top to bottom. One number sets all the random seeds | Supports auditing and repetition | Exact repeats need compatible package versions and the same runtime behavior |
| F8 | Plotted charts for 16 models | Plots confusion matrices, precision-recall and receiver operating characteristic curves, and selection rates by Ethnicity, all on test rows | Shows held-out behavior | None |
| F9 | Had no `requirements.txt` | Adds one with the exact versions of the run | Others can install the same packages | The versions will age |
| F10 | Installed packages during the run and did not check versions | Checks minimum versions, stops if the loaded and installed versions differ, and records the main versions | Old or mixed packages can change results without warning | More setup code |
| F11 | Spread its settings through the cells | Uses one settings block, with `FAST_MODE` for a quick check | Easier to review and test | Quick mode results are not findings |
| F12 | Saved only the chosen model | Also saves the baseline model as a reference, in the run output only | Lets others check the comparison | Risk of mistaking it for the main model |
| F13 | Its notebook settings show a Google Colab v6e-1 tensor processing unit (TPU) runtime with high random access memory (High-RAM) | Ran for 12 minutes on a Google Colab runtime with 8 processors and 51 GB of memory. The code trains on the central processing unit (CPU). The notebook now records the hardware it finds. Its saved settings still name a TPU runtime, but the run detected no TPU | Honest record of the run. The hardware type was not a modeling choice | None |
| F14 | A notebook cell wrote the README | I keep the README outside the notebook | The two can no longer overwrite each other | None |

### What did not change

These parts are the same as in v1:

- the dataset, the prediction target and the goal of the project
- HashingVectorizer with 16,384 columns per text field, and XGBoost
- recall as the priority metric, with a target of at least 70%
- the random seed, 42

## Earlier versions

- **Version 1.0 (v1.0)**, snapshot from November 2026; tag added December 23, 2026. This is the original work from July 2025, with a README I corrected after an audit. [docs/v1.0/README.md](docs/v1.0/README.md#corrections) has the full list of corrections.
