# Cross validation results of the entry (ens2)

Grouped cross validation inside the 189 training trees. Folds are grouped by tree (FI), site (SE)
and plot (NO), so no tree, site or plot is in both train and validation. Scores follow the
official rules (whorl F1 at 0.05 m, stem RMSE at the required heights). The test labels were not
used. Method and validation rules: METHODS.md. The tables are written by `scripts/cv_summary.py`
(`results/review/cv_ens2.txt`) from the saved per tree rows of the grouped runs, and agree with the
summary tables of those runs.

## Whorls

Standard split, repeats 0 to 2, F1 at 0.05 m (mean over trees).

| source | trees | F1 | precision | recall | Skill | Skill sd | Skill per repeat |
|--------|------:|-------:|-------:|-------:|-------:|-------:|-------------------------|
| FI | 131 | 0.8184 | 0.8334 | 0.8102 | 0.6987 | 0.0050 | 0.6999, 0.7041, 0.6920 |
| SE | 25 | 0.8072 | 0.7673 | 0.8623 | 0.5902 | 0.0030 | 0.5870, 0.5943, 0.5893 |
| NO | 33 | 0.4330 | | | 0.1140 | 0.0019 | 0.1128, 0.1125, 0.1166 |

Mean Skill over the three sources: 0.4676 (sd over repeats 0.0019). Skill is the comparison
with the baseline combined F1 of the source (FI 0.3972, SE 0.5294, NO 0.3601). Precision and
recall are pooled over the trees of a repeat. The NO rows were saved with F1 only.

Variants in the table: FI is the final model at its cross validation threshold (0.35); the entry
uses 0.37, which was chosen among cross validation equivalent candidates with leaderboard feedback
(METHODS.md, Leaderboard feedback). SE is the final model with the independent member blended in.
NO is the context decoder.

## Stem

Standard split, repeats 0 to 9, official rule, training trees weighted to the test heights.
RMSE in m.

| model | pooled | FI | SE | NO |
|-------|-------:|-------:|-------:|-------:|
| entry (FI member average, SE and NO c6) | 0.01042 | 0.00996 | 0.00591 | 0.01460 |
| c6 alone | 0.01063 | 0.01025 | 0.00591 | 0.01460 |

Pooled RMSE of the entry per repeat: mean 0.01042, sd 0.00012. Bias -0.00004 m.
