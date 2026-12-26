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
- Random Forest, Logistic Regression, SVM (RBF, probability=True), KNN (`k=5`), Decision Tree, Gradient Boosting, Gaussian Naive Bayes.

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
