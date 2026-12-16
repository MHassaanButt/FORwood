# Whorl detection and stem profiles for FOR-wood (entry ens2)

This repository holds the code behind our FOR-wood benchmark entry `results/uploads/ens2.zip`
(submission ID 1087922). One command rebuilds that file from the data.

## The task

Each input is the point cloud of one tree. There are two tasks:

* Whorls: find the heights of the whorls. A whorl is a ring of branches that leave the stem at
  one height. Scored by F1, where a prediction matches a label within 5 cm.
* Stem profile: give the stem diameter by height, at 0.6, 1.3 and 2 m and then every metre.
  Scored by RMSE.

The trees come from three sources: FI and SE (terrestrial scans) and NO (airborne scans).

## Figures

Training trees with held out cross validation predictions (repeat 0). Each tree is the one with
the median whorl F1 of its source, not the best one. Made by `scripts/figures.py`.

![FI tree](docs/whorls_stem_fi.png)

*FI tree 710, median whorl F1 of 131 FI trees (F1 0.848). Left: side view of the cloud, labelled
whorls in blue, predicted in orange. Right: predicted and reference stem profile.*

![NO tree](docs/whorls_stem_no.png)

*NO airborne tree plot2_tree31, median whorl F1 of 33 NO trees (F1 0.436). The sparse crown makes
NO much harder: the decoder keeps teeth of a regular comb.*

![Stem diameter](docs/stem_scatter.png)

*Predicted against reference diameter for all 189 training trees, by source, with RMSE per source
(repeat 0, unweighted).*

## Method

We track the stem axis of each tree and fit a circle per height slice. For whorls, a LightGBM model
and a small 1D U-Net score every centimetre along the stem, and peaks above a tuned threshold become
whorls. For SE we blend in the heat of an independent open source 1D CNN. For NO the clouds are too
sparse for peaks, so a two stage classifier keeps or drops the teeth of a regular comb. Stem
profiles come from a robust radius per slice with a LightGBM correction; for NO from a taper shape
scaled by a diameter predicted from crown and stem widths. Every setting is tuned on inner folds of
the training trees, grouped by tree (FI), site (SE) or plot (NO). METHODS.md gives the details,
the validation and how settings were selected. No external data and no pretrained weights are used.

## Cross validation results

Grouped 5 fold cross validation on the 189 training trees (`results/review/cv_ens2.txt`). Whorl F1
at 0.05 m, repeats 0 to 2. Stem RMSE with the official rule, repeats 0 to 9, weighted to the test
tree heights.

| source | trees | whorl F1 | Skill | stem RMSE (m) |
|--------|------:|---------:|------:|--------------:|
| FI     | 131   | 0.8184   | 0.699 | 0.00996 |
| SE     | 25    | 0.8072   | 0.590 | 0.00591 |
| NO     | 33    | 0.4330   | 0.114 | 0.01460 |
| all    | 189   |          | 0.468 (mean) | 0.01042 (pooled) |

Skill compares F1 with a regular comb baseline tuned on the training trees: (F1 - comb F1) /
(1 - comb F1).

## Install

Python 3.10 on Linux x86_64 (we used 3.10.18).

    python3.10 -m venv .venv
    . .venv/bin/activate
    python -m pip install -r requirements.lock      # exact versions
    python -m pip install -r requirements_dev.txt   # tests and linters
    make check                                      # ruff, bandit, pytest

A GPU is needed only to train the nets. The weights and inference paths run on CPU.

## Reproduce

Put FOR-wood v2 and the v1 labels in two folders, then run the weights path (about 17 minutes on
CPU):

    curl -L -o ens2_weights.tar https://github.com/MHassaanButt/FORwood/releases/download/review-ens2/ens2_weights.tar
    make reproduce-weights DATA=/path/to/forwood_v2 DATA_V1=/path/to/forwood_v1 WEIGHTS=ens2_weights.tar

The last line of `results/review/compare.txt` should read `RESULT: EXACT (zip sha256 equal)`, with
zip sha256 `f610cad13b5f3dd1cb739f756a516b1a53f1dc5dd326e41280bb38bcfc4debc9`. `make reproduce`
trains every net instead (4 to 5 hours on CPU).

`make reproduce-weights` reuses the net predictions shipped in the tar. It loads no net.
`make reproduce-inference` takes the same arguments, uses only the 24 nets from the tar and
recomputes their predictions from the weights (about 47 minutes on 8 CPU cores). Our results:

| command | net predictions | result against the entry |
|---------|-----------------|--------------------------|
| `make reproduce-weights` | shipped | exact, zip sha256 `f610cad1...` |
| `make reproduce-inference` | recomputed on CPU | **not exact**, zip sha256 `b7d882a2...` |

With recomputed predictions the stem file is identical. The whorl file has the same 3183 rows in
count and whorl F1 1.0000 against the entry at 5 cm for FI, SE and NO, but 1577 FI rows differ in
height, by at most 8 mm. REPRODUCE.md covers the data layout, the steps, runtime and the results of
all paths.

## Repository layout

    src/pcw/        library code
    scripts/        entry points: reproduce.py, reproduce.sh, cache builders, CV, figures
    configs/        the two configurations of the entry
    third_party/    the vendored open source member with its licence
    tests/          pytest on synthetic trees
    results/        the entry zip, rebuild outputs and CV summaries
    docs/           figures

## Licence and data

Code: MIT (LICENSE). `third_party/` keeps its own MIT licence. The data are not included. Please
cite the FOR-wood data when you use this work:

* FOR-wood v2, Zenodo, doi:10.5281/zenodo.24083541
* FOR-wood v1 (labels), Zenodo, doi:10.5281/zenodo.23012506
