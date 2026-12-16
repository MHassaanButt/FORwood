# Whorl detection and stem profiles for FOR-wood (entry ens2)

This repository holds the code behind our benchmark entry `results/uploads/ens2.zip`
(submission ID 1087922). It rebuilds that file from the competition data with one command.

zip sha256 `f610cad13b5f3dd1cb739f756a516b1a53f1dc5dd326e41280bb38bcfc4debc9`
(`branch_references.csv` sha256 `a1839da002d35c70...`, `stem_references.csv` sha256
`a4615dd568856778...`; full values in `results/review/compare_weights_path.txt`).

## Method in short

Each tree is one cloud. We track the stem axis and fit circles per slice. Both tasks are then
learned per source (FI and SE terrestrial, NO airborne). METHODS.md gives the details and the
validation.

| task  | FI | SE | NO |
|-------|----|----|----|
| whorl | per centimetre features along the stem; LightGBM detector plus a 1D U-Net heat (3 seeds, test time views); peak picking with threshold 0.37 | the same model, with the heat of an independent 1D CNN member blended in (weight 0.25) | a comb of teeth on whole centimetres; teeth kept by a two stage tooth classifier (calibrated net heat, crown droop profile, neighbour context) |
| stem  | average of three profiles: q30 inner radius model, tracked radius model, member profile (0.5, 0.25, 0.25) | q30 inner radius model with LightGBM correction | taper shape times D at 1.3 m from crown and stem class widths, plus an offset |

Every setting is tuned inside the training trees, on inner folds grouped by tree (FI), site (SE)
or plot (NO). `third_party/` holds an open-source component under its own licence. No external data and no
pretrained weights are used.

## Install

Python 3.10 on Linux x86_64. The entry was built and rebuilt with Python 3.10.18.

    python3.10 -m venv .venv
    . .venv/bin/activate
    python -m pip install -r requirements.lock      # exact versions (torch 2.14.1, CUDA 13.0 build)
    python -m pip install -r requirements_dev.txt   # tests and linters (make check)

`requirements.txt` lists the direct dependencies without versions. A GPU is needed only to train
the nets (full path). The weights path runs on CPU.

## Data

1. FOR-wood v2 (Zenodo 10.5281/zenodo.24083541): `train/laz/*.laz`, `train/branch_references.csv`,
   `train/stem_references.csv` and the 64 test clouds in `test/laz/` from the benchmark page.
2. FOR-wood v1 labels (Zenodo 10.5281/zenodo.23012506): `train/stem_references.csv` and
   `train/branch_references.csv`. The FI and SE stem model is trained on the v1 stem labels
   (METHODS.md). The v1 clouds are the same as in v2 and are not read.

The rebuild expects the two folders as `./dataset` and `./dataset_v0`. `make reproduce` links
them when you pass their paths. `results/review/data_version.txt` holds the checksum of the label
files and the cloud list. It must match the one in this repository.

## Reproduce

Full path. This trains every net (24 nets; it runs on CPU too, about 4 to 5 hours):

    make reproduce DATA=/path/to/forwood_v2 DATA_V1=/path/to/forwood_v1

Weights path. The shipped nets replace training, and everything else runs from the raw clouds:

    make reproduce-weights DATA=/path/to/forwood_v2 DATA_V1=/path/to/forwood_v1 WEIGHTS=ens2_weights.tar

`scripts/reproduce.sh` is the same command without make. It sets PYTHONHASHSEED=0,
CUBLAS_WORKSPACE_CONFIG=:4096:8 and strict deterministic torch kernels. It then runs
`python scripts/reproduce.py run`. Each step is a separate process with fixed seeds for python,
numpy, torch and LightGBM (`src/pcw/determinism.py`). The steps are:

| step | what it does |
|------|--------------|
| version | checksum of the data (`results/review/data_version.txt`) |
| stem_data, whorl_data, seq_data, view_data, insert_data, inner_data, tooth_data, member_features | per tree caches from the clouds |
| nets_s0, nets_s1, nets_s2 | our nets, seeds 0 to 2: 3 inner splits and the final fit each, with their test time views |
| member_nets | the member's 1D CNN, seeds 0 to 2, on the same splits |
| no_scores | score dump of the final whorl model for the NO decoder |
| whorls_fise, whorls_no, stem | the rows of each part (`results/review/parts/`) |
| zip | `results/review/ens2_rebuilt.zip`, then the comparison |

`python scripts/reproduce.py list` prints the steps with their commands. `--from <step>` resumes a
run. Steps whose outputs exist in `cache/` load them and do not recompute.

### Expected output

`results/review/compare.txt` compares `results/review/ens2_rebuilt.zip` with
`results/uploads/ens2.zip`. It reports row counts, identical rows, per tree whorl differences,
the largest D change, and the sha256 of both csv files and both zips. The expected result is
`RESULT: EXACT (zip sha256 equal)`, with zip sha256 `f610cad1...` as above. The zip members carry
the timestamp of the entry (2026-12-07 22:06:42). The deflate output depends on zlib, and we used
zlib 1.2.13. A zlib-ng build can give a different zip sha256 even when both csv files are
identical. The comparison reports that case separately.

### Our reproduction results

We ran both paths from fresh clones of this repository on CPU nodes (AMD EPYC 9684X, Python
3.10.18, torch 2.14.1+cu130, numpy 2.2.6 with OpenBLAS 0.3.29, LightGBM 4.7.0, zlib 1.2.13; full list
in `results/review/environment_cpu.txt`).

| path | result | files |
|------|--------|-------|
| weights path | **exact**: zip sha256 `f610cad1...` equal to the entry, every row of both csv files identical | `compare_weights_path.txt`, `steps_weights_path.csv` |
| full path on CPU, run 1 | zip sha256 `d7f851aa...`: differs from the entry | `compare_full_cpu_run1.txt`, `steps_full_cpu_run1.csv` |
| full path on CPU, run 2 | zip sha256 `d7f851aa...`: byte identical to run 1 | `compare_full_cpu_run2.txt`, `steps_full_cpu_run2.csv` |

The full path is deterministic: the two CPU runs give the same zip, the same predictions of all 24 nets
(1656 files) and the same tensors in every saved net. It does not give the entry, because the nets
of the entry were trained on a GPU (RTX 8000). Training is not bit exact between GPU and CPU
arithmetic. A net trained on CPU agrees with its GPU twin (same seed and split) at a median heat
correlation of 0.70. Two GPU nets with different seeds agree at 0.65. So the CPU nets are as close
to the entry as a reseeded GPU training. Against the entry, the CPU rebuild gives:

* `stem_references.csv`: identical, all 15179 rows (the stem models use no net).
* `branch_references.csv`: 3374 rows against 3183. Whorl F1 of the rebuilt rows against the entry
  rows, 5 cm matching: FI 0.938, SE 0.928, NO 0.865. NO has 196 more whorls; its tooth classifier
  reads the calibrated net heat.

Everything before the nets is also exact: the 2783 per tree cache files of the data steps are
identical between the two runs, and identical to the files that built the entry except two member
feature files (the `feat` cache of the member) that differ in the last bit (at most 1.1e-15). We did not run the full
path on a GPU for this review: no GPU was free. A GPU run with the same card and software may or may
not reproduce the nets bit for bit. The weights path is the exact route.

Runtime and disk (CPU, 8 workers for the data steps, 32 cores per net job; `steps_*.csv` per step):

| part | time |
|------|------|
| data steps (version to member_features) | 10.5 to 11 min |
| our nets, per seed (4 nets with views) | 59 to 73 min, CPU |
| member nets (12) | 48 to 70 min, CPU |
| no_scores, whorls_fise, whorls_no, stem, zip | 6.5 to 7 min |
| full path, steps in sequence as `make reproduce` runs them | 4.1 to 4.9 h, CPU |
| full path, the 4 net steps as parallel jobs (`scripts/reproduce.py step <name>`) | about 1 h 55 min |
| weights path, all steps | 16.5 min |

Disk: data 918 MB (v2) plus the v1 labels, caches about 1 GB, weights tar 245 MB, Python
environment about 6 GB.

The weights tar is `ens2_weights.tar` (245 MB), an asset of the `review-ens2` release of this
repository, under the MIT licence:

    https://github.com/MHassaanButt/FORwood/releases/download/review-ens2/ens2_weights.tar
    sha256 665ea5ed27860d0b4f11afd29843419f31ba568053252f23ef7ed959052e0a2c

    curl -L -o ens2_weights.tar https://github.com/MHassaanButt/FORwood/releases/download/review-ens2/ens2_weights.tar
    sha256sum ens2_weights.tar

It holds the 24 trained nets and their cached predictions; `results/review/weights_manifest.json`
lists every file with its sha256, and the unpack step checks them.

## Cross validation results

`results/review/cv_ens2.txt` (made by `scripts/cv_summary.py`) and METHODS.md. Standard split
with 5 grouped folds:

* whorl F1 at 0.05 m: FI 0.8184, SE 0.8072, NO 0.4330
* Skill: FI 0.699, SE 0.590, NO 0.114, mean 0.468
* stem RMSE: pooled 0.01042 m (FI 0.00996, SE 0.00591, NO 0.01460)

`results/cv_summary.md` holds the same numbers as tables.

## Repository layout

    src/pcw/        library: io, geometry, stem, inner, nostem, whorl, seqmodel, tta, no, notooth,
                    decode, ensemble, scoring, submit, cv, gates, reproduce, determinism, ...
    scripts/        entry points (reproduce.py and reproduce.sh, cache builders, CV, zips)
    configs/        one yaml per experiment; the entry uses full_v12.yaml and whorl_v10c.yaml
    third_party/    an open-source component with its licence
    tests/          pytest on synthetic trees (make check runs ruff, bandit and pytest)
    results/        uploads (the entry zip), review (rebuild outputs), cv_summary.md

`ens2_fi_joint` (better FI stem rows) is a post benchmark improvement. It is not part of the entry,
was not uploaded because the submission limit had been reached, and its zip is not in this
repository. See METHODS.md.

## Licence

MIT (LICENSE). `third_party/` keeps its own MIT licence file. The FOR-wood data are not
included.
