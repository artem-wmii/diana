# Granula Web — Technical Knowledge Base

Granula Web implements rough-set / rough-mereological granulation, interactive c-granules (ERGR), the CSG classifier family, standard scikit-learn classifiers, XAI, AutoML, and data-leakage monitoring.

## 1. Granulation Techniques (c-Granules / ERGR)
Base tolerance: `ε = 0.15` on min-max scaled training features (no test clipping).

- **STD (Standard Fixed-Radius):** Groups neighbors agreeing on at least `ceil(r * d)` attributes within `ε = 0.15`, regardless of class. Label = majority class. Uses manual radius `r`.
- **CD (Concept-Dependent Fixed-Radius):** Like `STD`, but includes only neighbors of the **same decision class** as the center. Every granule is class-pure. Uses manual radius `r`.
- **HOM (Homogeneous Adaptive-Radius):** No manual radius. For each object `i`, finds `kc` = max matching attributes with any opposing-class object, and includes all neighbors strictly closer (`m > kc`). Guaranteed 100% class-pure; exact conflicts become singletons.
- **I-NOV (Interactive Novelty Weighting):** Same granules and cover order as `HOM`, but reduces the weight of already-covered members to `γ = 0.20` when computing the prototype centroid, pulling prototypes toward fresh regions.
- **I-REL (Interactive Shell Expansion):** Expands a `HOM` granule to the largest ball with `≥ 85%` purity when enough fresh objects are gained. Achieves high reduction; best used inside **ERGR Ensemble** rather than external classifiers like Random Forest.
- **I-GUARD (Interactive Conflict Guard):** Extends `I-NOV` by evaluating 4 candidate centroids against the top-5 closest opposing-class witnesses, repairing the centroid if it drifts too close to another class.
- **I-ADAPT (Local Threshold Adaptation):** Tests stepping the homogeneous threshold down by 1 (`hk[i] - 1`) when `hk[i] > 1`, local purity `≥ 85%`, enough fresh objects are gained, and granule size `≤ 3×` original.
- **I-CM (Synchronous Conflict Messages):** After building an initial immutable reflection, each granule reads the 3 nearest opposing sender prototypes and repairs its centroid when conflict margin `own - opp < 0.025`.
- **I-LISTEN (Minority Conflict Split):** Receives conflict messages from up to 3 opposing sender prototypes + 5 opposing training objects. For minority concepts (`freq < n / k`) with `|fresh| ≥ 3` and mixed conflict margin (`< 0.025`), splits into disjoint *retain* and *split* granules using arithmetic mean representatives.
- **Fixed-Radius Interactive Hybrids (`STD+NOV`, `STD+GUARD`, `STD+CM`, `CD+NOV`, `CD+GUARD`, `CD+CM`, `CD+LISTEN`, `CD+LISTEN-B`):** Apply the interactive mechanisms directly to `STD` or `CD` neighborhoods.

## 2. Classifiers
### CSG Family (Classifier based on Simple Granules of Knowledge)
Non-parametric, similarity-based classifier operating directly on granule prototypes (`k_n = min(9, |Z|)` nearest prototypes):
- **CSG-EPS:** Binary `ε`-indiscernibility similarity.
- **CSG:** Graded similarity (`ε`-match + L1 term).
- **CSG-M:** Graded similarity weighted by local attribute stability.
- **CSG-B:** Balanced decision-support correction dividing class support by `√count_c` (number of prototypes assigned to class `c`), then renormalizing. Significantly boosts **Balanced Accuracy** on imbalanced datasets (e.g., `I-LISTEN-B`, `HOM-B`, `CD-B`, `STD-B`).

### Standard scikit-learn Classifiers
- Random Forest, Extra Trees (balanced), Logistic Regression (StandardScaler pipeline), SVM (RBF, StandardScaler pipeline), KNN (`k=5`), Decision Tree, Gradient Boosting, Gaussian Naive Bayes.

### Epsilon-Weighted Classifiers (Series 8 & 9)
Dynamic per-attribute normalized distance reward/penalty classifiers with class-mean normalization (preventing majority-class dominance):
- **EPS-811:** Base normalized L1 distance averaged per class (invariant to `ε`).
- **EPS-813:** Symmetric reward/penalty (`1+ε` for `δ ≥ ε`, `1/(1+ε)` for `δ < ε`, default `ε=0.17`).
- **EPS-815:** Asymmetric distance weighting (`δ` for `δ ≥ ε`, `δ/ε` for `δ < ε`, default `ε=0.30`).
- **EPS-904:** Sinusoidal bounded modulation (`1 + ε + |sin(rad(2i))|`, default `ε=0.15`).
- **EPS-9v-dist:** Permutation-invariant distance-driven sinusoidal modulation (`1 + ε·sin(πδ)`, default `ε=0.40`).
- **EPS-8v-fisher:** `EPS-813` weighted per attribute by training-fold Fisher separability ratio with automatic `O(n·d)` Fisher midpoint `ε` estimation (`auto_eps_`).

All 6 `EPS-*` classifiers are included in **AutoML Report**, **Benchmark**, **Noise Stress Test**, **Classify**, **Train/Test**, **Cross-Validation**, and **LOO**.

## 3. ERGR Ensemble Aggregation Operators
Multiple random-order granule reflections (default `50` seeds) combined via:
- **AVG:** Mean class probability across committee members.
- **PL (Plurality):** Majority vote with probability tie-breaking.
- **POSS-S:** Sum of normalized possibility distributions.
- **SPA (Surprisingly Popular Algorithm):** Leave-one-out meta-CSG support adjustment (`2 * observed_votes - predicted_meta_votes`).

## 4. Safety, Preprocessing & Diagnostics
- **Auto-Preprocessing Alignment:** Stores fitted `MinMaxScaler`, `StandardScaler`, or `Discretizer` bin edges in `prep_pipeline` and automatically applies them to raw test data during `Classify` (no test leakage).
- **Integrity / Data Leakage Monitor:** Detects self-evaluation, SHA-256 duplicate datasets loaded twice (`content_hash`), ancestor/descendant leakage, shared root outside clean `Split in Two`, and exact row overlap.
- **XAI & Analytics:** SHAP (`shap_summary`, `shap_values` beeswarm, `shap_dependence`), LIME (`lime_local`), Permutation Importance, Surrogate Decision Tree, PCA, t-SNE, ROC/AUC, Calibration Curve, Learning Curve, Correlation Heatmap, Quartile Heatmap, Skewness/Kurtosis, ANOVA Hypothesis Tests.
- **AutoML Report:** Benchmarks all 10 classifiers (7 sklearn + `CSG`, `CSG-B`, `CSG-EPS`), best-model confusion matrix, top feature importances, Noise Stress Test, and recommendations (printable to PDF).

## 5. Manual-Emulation Experiment Workflows
When the user asks for an experiment, emulate the manual Workspace step-by-step so every intermediate node (`train`, `test`, granulated systems, result nodes) appears on the canvas with proper lineage and data-leakage checks.

### Scenario A: Compare granulation methods with a specific classifier on a TT split
Example: *"Compare CD and STD on TT split 0.5 using SVM"*
1. Ensure dataset is loaded (`get_loaded_datasets` → `list_data_files` → `load_data_file`).
2. `split_dataset(dataset_id, test_size=0.5)` → get `train_id` and `test_id`.
3. For each requested method (`CD`, `STD`, `HOM`, `I-NOV`, etc.):
   `cgran_granulate(dataset_id=train_id, mode=method, radius=...)` → get `gran_id`.
   (Do NOT call `cgran_compare_all` when the user specifies a custom classifier like SVM, RF, KNN, etc. — `cgran_compare_all` runs its own CSG-based ERGR comparison.)
4. For each `gran_id`:
   `classify_pair(train_dataset_id=gran_id, test_dataset_id=test_id, clf_name="svm")`.
5. Optionally include the raw `train_id` baseline:
   `classify_pair(train_dataset_id=train_id, test_dataset_id=test_id, clf_name="svm")`.
6. Summarize side-by-side in a table (Method, Granules, Reduction %, Accuracy, Balanced Accuracy, Macro-F1) and explicitly state all defaults used (e.g., `radius=0.5`).

### Scenario B: Preprocessing + Classification (no leakage)
1. `split_dataset(dataset_id, test_size=...)` → `train_id`, `test_id`.
2. `run_preprocessing(dataset_id=train_id, method=...)` → `prep_train_id` (NEVER preprocess the whole dataset before splitting).
3. `classify_pair(train_dataset_id=prep_train_id, test_dataset_id=test_id, clf_name=...)` (Auto-Preprocessing Alignment transforms raw `test_id` automatically).

### Scenario C: ERGR Ensemble comparison
- To compare all 9 granulation methods with ERGR/CSG ensembles: `cgran_compare_all(train_dataset_id=...)`.
- To compare specific modes or CSG variants (`CSG`, `CSG-M`, `CSG-B`, `CSG-EPS`): `split_dataset` → call `cgran_ensemble(train_dataset_id=train_id, test_dataset_id=test_id, mode=..., csg_variant=..., n_seeds=...)` for each combination.

### Scenario D: Radius sweep or interactivity ablation
- Fixed-radius sweep (`STD` vs `CD`, `r = 0.2..0.95`): `cgran_radius_sweep(train_dataset_id=...)`.
- Base vs interactive / `CSG-B` variants (`HOM`, `CD`, `STD`): `cgran_interactivity_study(train_dataset_id=...)`.

### Scenario E: Balancing / outlier removal before classification
1. `split_dataset(dataset_id, test_size=...)` → `train_id`, `test_id`.
2. Apply `dataset_op("balance", train_id)` or `run_outlier_detection(train_id)` ONLY on `train_id`.
3. Evaluate with `classify_pair(modified_train_id, test_id, clf_name=...)` (and compare against unmodified `train_id`).

### Scenario F: Benchmarks, AutoML & Feature Analysis
- All 10 classifiers: `run_benchmark(dataset_id, test_size=...)`.
- Full diagnostic report: `run_automl_report(dataset_id)`.
- Noise robustness: `run_noise_test(dataset_id)`.
- Feature selection / RST: `run_rfe`, `run_hypothesis_tests`, `run_feature_importance`, `run_rst_analysis`.

### Choosing Between Atomic Workflows vs. All-in-One Tools
- Use **atomic Workspace workflows** (`split_dataset` → `cgran_granulate` / `run_preprocessing` → `classify_pair`) when the user specifies custom parameters (e.g., a specific classifier like SVM/RF/KNN, a custom `test_size`, or specific granulation methods).
- Use **all-in-one tools** when the user asks broadly for a comprehensive study or built-in comparison: `cgran_compare_all` (*Compare granulation methods*), `cgran_radius_sweep`, `cgran_interactivity_study`, `run_benchmark`, `run_automl_report`, `run_noise_test`.

### Golden Rule for Data Leakage
For **atomic multi-step workflows**, always split **first** (`split_dataset`), then granulate / preprocess / balance / remove outliers **only on the training node**, and finally classify the untouched **test node** (`classify_pair`).
For **all-in-one tools** (`cgran_compare_all`, `cgran_radius_sweep`, `cgran_interactivity_study`, `run_benchmark`, `run_automl_report`, `run_noise_test`), you do **not** need to pre-split the dataset — they handle their own internal splitting and evaluation.
