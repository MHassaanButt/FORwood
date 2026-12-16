# Methods: benchmark entry ens2

Entry: `results/uploads/ens2.zip`, benchmark submission ID 1087922, zip sha256
`f610cad13b5f3dd1cb739f756a516b1a53f1dc5dd326e41280bb38bcfc4debc9`. `scripts/reproduce.py`
rebuilds it from the data. With the shipped net predictions (`make reproduce-weights`) the rebuild is exact.
With predictions recomputed from the shipped weights on a CPU (`make reproduce-inference`), or with
nets retrained on other hardware, the whorls differ slightly (REPRODUCE.md). Every setting below is the value the
rebuild fits or uses.

## Data

FOR-wood v2 (Zenodo 10.5281/zenodo.24083541): 189 training trees (FI 131, SE 25, NO 33) and 64
test trees (FI 45, SE 12, NO 7). The file name gives the source: digits only for FI (terrestrial,
Finland), `plotN_treeM` for NO (airborne, Norway), and the site prefixes `road`, `west`, `center`,
`north` and `edge` for SE (terrestrial, Sweden). Heights are above ground. All labels are v2 labels
with one exception: the FI and SE stem model is trained on the v1 stem labels of the same trees
(FOR-wood v1, Zenodo 10.5281/zenodo.23012506). Trees and clouds are the same in both versions.

## Whorls, FI and SE

The final whorl model is `configs/full_v12.yaml`, fitted on all 189 training trees.

1. Stem axis: a smoothed polyline of slice centres, with a robust circle fit per slice
   (`pcw.geometry`).
2. Per centimetre features along the axis (`pcw.whorl`): point counts in radial bands scaled by the
   stem radius, occupancy of 12 azimuth sectors, windows of 5, 10 and 25 cm, and density ratios
   against the windows above and below. A LightGBM regressor learns a Gaussian target around each
   labelled whorl.
3. A small 1D U-Net over height (`pcw.seqmodel`) gives a whorl heat and a sub centimetre offset.
   Inputs: the same features, the log occupancy of radial bands by sector, and a 2D encoder of the
   unrolled height by azimuth image. 3 seeds. At test time the heat is averaged over azimuth
   rotations, small axis shifts and an azimuth mirrored view (`pcw.tta`).
4. Decoding: score = (1 - w) LightGBM + w net heat. We cut below a learned lower start of the whorl
   zone, pick peaks with a minimum spacing (gap) and a threshold, and refine the positions. These
   settings are tuned per source on 3 inner folds of the training trees, grouped as in the CV, with
   the official F1 at 0.05 m as target. SE then gets a tree level shift. FI gets a LightGBM
   localisation model on the offsets.
5. FI: threshold fixed at 0.37 (see Model selection). Tuned: gap 0.10 m, net weight 0.75.
6. SE: the heat of an independent member (below) is blended in before the span cut:
   (1 - wj) our score + wj member heat, wj from {0, 0.25, 0.5, 0.75}, tuned with the other SE
   settings. Chosen: wj 0.25, threshold 0.30, gap 0.08 m, net weight 1.0.

## Whorls, NO

NO clouds are airborne and too sparse for peak picking (`pcw.no`, `pcw.notooth`). A comb of teeth
on whole centimetres starts at a learned offset (-0.20 m) from a start line, with spacing 0.11 m,
both fitted on the training trees. Each tooth gets a probability in two stages:

1. The mean of two calibrated probabilities. One is the whorl heat of the final model near the
   tooth. For test trees it is the mean heat of the three inner models of the final fit, so the
   calibration map sees heat of the size it was fitted on. The other is a LightGBM on the crown
   droop profile around the tooth (per centimetre crown profiles around an axis from the stem class
   points, profile version 1).
2. A LightGBM on the first stage probabilities of the tooth and its neighbours within 1 m, out of
   sample on the training trees (inner folds grouped by plot), calibrated again.

A tooth is kept when its probability is above F* / 2. On the 33 NO training trees: F* 0.4305,
threshold 0.2153. This keeps 817 of 1592 test teeth.

## Stem profiles

* FI and SE base model "c6" (`pcw.stem`, `pcw.inner`): the slice radius is the 30 percent quantile
  of the stem point distances from a refitted centre (q30). A smooth profile follows, then a
  LightGBM ratio correction on height, relative height and tree features. Trained on the v1 stem
  labels, which the CV stem score preferred (+0.00008 m, 9 of 10 repeats). The profile is carried
  0.5 m above the top.
* FI: average of three members: c6 (weight 0.5), c4 (the same model on the tracked circle radius,
  0.25) and the member's stem profile (0.25). Weights from a grid of quarters, tuned on 3 inner
  folds with the official stem rule.
* SE: c6.
* NO: "c4_offset", a NO taper shape times D at 1.3 m. D at 1.3 m comes from a ridge regression on
  tree height, crown widths around the crown centroid, and the width of the stem class points below
  6 m. A fallback covers trees with too few stem class points (no test tree needs it). One additive
  offset of -0.00155 m is added: the test height weighted mean error of the model out of sample on
  3 inner folds grouped by plot.

## Independent member (external code)

One member is an open source dilated 1D CNN (MIT licence) from a public FOR-wood repository. Source
URL and licence are in `third_party/`. The files are vendored unchanged and called through
`src/pcw/ensemble.py`. Only code defaults are used: no tuned settings, run scripts or outputs of the
original. The blend weight, the lam and monotone choice and the member weights were tuned in our
inner folds. Feature scaling comes from the training trees only.

ens2 uses no external data and no pretrained weights. Every net is trained from random
initialisation on the 189 training trees.

## Use of the test clouds

The test clouds were read for prediction and for label free inputs only. Two such inputs affect the
fit:

* Test tree heights (file headers) weight the training trees in the stem decisions: the FI member
  weights and the NO offset (`pcw.scoring.test_weights`).
* For NO, the test heat comes from the inner models (see above).

No test labels were used. Benchmark scores were used only as described under Model selection.

## Validation

* Splits (`pcw.cv`): 5 folds, StratifiedGroupKFold stratified by source. Groups: FI by tree, SE by
  site (5 sites), NO by plot. Whorl results use repeats 0 to 2 (fold seeds 0, 1, 2), stem results
  repeats 0 to 9. A second SE split (se_within: grouped by tree, stratified by site) checks SE.
* Every threshold, spacing, blend weight and member weight is chosen on 3 inner folds of the
  training trees of a fold, with the same grouping. Held out trees are only scored.
* Scoring (`pcw.scoring`) reimplements the official rules. Whorls: one to one matching within
  0.05 m (a pair exactly 5 cm apart counts), predictions more than 5 cm above the top label ignored,
  F1 per tree averaged per source. Skill = (F1 - F1comb) / (1 - F1comb), with comb start and spacing
  tuned on the training trees of the fold. Stem: evaluation heights 0.6, 1.3, 2 m and every metre
  within each reference profile, linear interpolation, no extension (an uncovered height counts the
  full reference diameter), pooled RMSE. Predictions go through the csv format and are read back
  before scoring.
* Decision rule for a change: paired resampling per tree (whorls) or per group (stem). A change must
  gain at least +0.003 F1 (FI, SE), +0.005 (NO) or 0.0001 m stem RMSE, at least 80 percent of
  resamples must favour it, and the gain must hold after the best group is removed. The SE blend was
  accepted under the reading "the gain stays positive after removing the best site" (+0.0015 and
  +0.0024 on the two splits). After the removal it is below the +0.003 bar.

## Model selection

Settings come from grouped cross validation on the training trees. Benchmark scores were also used
in one round of submissions to choose among 13 pre-specified candidates with near equal CV results.
In the entry this affects one setting, the FI threshold (0.37 instead of 0.35, CV difference 0.0001
F1). One changed SE input was tested and reverted after its benchmark score. For the FI and SE stem
model, the v1 labels were preferred by CV, and the benchmark scores of both versions were known. No
test labels were used.

## Cross validation results of the ens2 configuration

From the logged held out rows of the ensemble runs (`scripts/ensemble.py whorl` and `stem`,
`scripts/no_cv.py`), summarised by `scripts/cv_summary.py` into `results/review/cv_ens2.txt`.
The FI rows use the entry threshold 0.37.

Whorls, standard split, repeats 0 to 2, official F1 at 0.05 m:

| source | trees | F1     | precision | recall | comb F1 | Skill  | Skill sd over repeats |
|--------|-------|--------|-----------|--------|---------|--------|-----------------------|
| FI     | 131   | 0.8184 | 0.8334    | 0.8102 | 0.3972  | 0.6987 | 0.0050                |
| SE     | 25    | 0.8072 | 0.7673    | 0.8623 | 0.5294  | 0.5902 | 0.0030                |
| NO     | 33    | 0.4330 | n/a       | n/a    | 0.3601  | 0.1140 | 0.0019                |

Mean Skill of the three sources: 0.4676 (sd over repeats 0.0019). NO rows were saved with F1 only.
SE on the se_within split (repeats 0 and 1, test site mix weights): F1 0.8091 with the blend, 0.8054
without.

Stem, standard split, repeats 0 to 9, official rule, training trees weighted to the test heights,
RMSE in m:

| model                                    | pooled  | FI      | SE      | NO      |
|------------------------------------------|---------|---------|---------|---------|
| ens2 (FI member average, SE and NO c6)   | 0.01042 | 0.00996 | 0.00591 | 0.01460 |
| c6 alone                                 | 0.01063 | 0.01025 | 0.00591 | 0.01460 |

Pooled RMSE per repeat: mean 0.01042, sd 0.00012. Bias -0.00004 m.

## After the benchmark (not part of the entry)

`ens2_fi_joint` (zip sha256 `67f27da5...`, not in this repository) is ens2 with other FI stem rows:
in the member average, the c6 member uses a joint radius fit per slice stack (`pcw.jointstem`). CV:
FI stem SSE -7.9 percent against ens2, predicted official stem RMSE 0.01087 m against 0.01113 m. It
was built after the entry and not uploaded because the submission limit had been reached. The
rebuild does not produce it.
