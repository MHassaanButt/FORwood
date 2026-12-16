# Reproducing the entry ens2

The rebuild makes `results/review/ens2_rebuilt.zip` from the raw clouds and compares it with the
entry `results/uploads/ens2.zip` (zip sha256
`f610cad13b5f3dd1cb739f756a516b1a53f1dc5dd326e41280bb38bcfc4debc9`; `branch_references.csv`
sha256 `a1839da002d35c70...`, `stem_references.csv` sha256 `a4615dd568856778...`; full values in
`results/review/compare_weights_path.txt`).

## Data

1. FOR-wood v2 (Zenodo 10.5281/zenodo.24083541): `train/laz/*.laz`, `train/branch_references.csv`,
   `train/stem_references.csv` and the 64 test clouds in `test/laz/` from the benchmark page.
2. FOR-wood v1 labels (Zenodo 10.5281/zenodo.23012506): `train/stem_references.csv` and
   `train/branch_references.csv`. The FI and SE stem model is trained on the v1 stem labels
   (METHODS.md). The v1 clouds are the same as in v2 and are not read.

The rebuild expects the two folders as `./dataset` and `./dataset_v0`. `make reproduce` links them
when you pass their paths. `results/review/data_version.txt` holds the checksum of the label files
and the cloud list. Yours must match it.

## Three paths

Weights path. `make reproduce-weights` reuses the shipped net predictions. No net is trained or
loaded. Everything else runs from the raw clouds, on CPU:

    curl -L -o ens2_weights.tar https://github.com/MHassaanButt/FORwood/releases/download/review-ens2/ens2_weights.tar
    sha256sum ens2_weights.tar   # 665ea5ed27860d0b4f11afd29843419f31ba568053252f23ef7ed959052e0a2c
    make reproduce-weights DATA=/path/to/forwood_v2 DATA_V1=/path/to/forwood_v1 WEIGHTS=ens2_weights.tar

The tar (245 MB, MIT licence) is an asset of the `review-ens2` release. It holds the 24 trained
nets and their cached predictions. `results/review/weights_manifest.json` lists every file with its
sha256, and the unpack step checks them.

Inference path. `make reproduce-inference` recomputes the net predictions from the weights. It takes
the same arguments:

    make reproduce-inference DATA=/path/to/forwood_v2 DATA_V1=/path/to/forwood_v1 WEIGHTS=ens2_weights.tar

Only the 24 net files (`cnn/*.pt`, `cnn1d/net/*.pt`) are placed in the cache. The run stops if the
cache already holds a prediction, or if any net would be trained. All 1656 prediction files (1644 in
`cnnpred` and `mirror`, 12 in `cnn1d/heat`) are then computed by inference and compared with the
shipped ones (`results/review/inference_predictions.txt`). On CPU the rows differ from the entry (see
Our results), so the comparison exits with status 1 and make reports an error after the last step.

Full path. This trains every net (24 nets; on CPU about 4 to 5 hours):

    make reproduce DATA=/path/to/forwood_v2 DATA_V1=/path/to/forwood_v1

## What runs

`scripts/reproduce.sh` is the same command without make. It sets PYTHONHASHSEED=0,
CUBLAS_WORKSPACE_CONFIG=:4096:8 and strict deterministic torch kernels, then runs
`python scripts/reproduce.py run`. Each step is a separate process with fixed seeds for python,
numpy, torch and LightGBM (`src/pcw/determinism.py`).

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

## Expected output

`results/review/compare.txt` compares the rebuilt zip with the entry: row counts, identical rows,
per tree whorl differences, the largest D change, and the sha256 of both csv files and both zips.
The expected last line is `RESULT: EXACT (zip sha256 equal)`. The zip members carry the timestamp
of the entry (2026-12-07 22:06:42). The deflate output depends on zlib; we used zlib 1.2.13. A
zlib-ng build can give another zip sha256 even when both csv files are identical. The comparison
reports that case separately.

## Our results

We ran all paths from fresh clones on CPU nodes (AMD EPYC 9684X, Python 3.10.18, torch
2.14.1+cu130, numpy 2.2.6 with OpenBLAS 0.3.29, LightGBM 4.7.0, zlib 1.2.13; full list in
`results/review/environment_cpu.txt`).

| path | result | files |
|------|--------|-------|
| weights path (shipped predictions) | **exact**: zip sha256 `f610cad1...`, every row of both csv files identical | `compare_weights_path.txt`, `steps_weights_path.csv` |
| inference path (predictions recomputed) | **not exact**: zip sha256 `b7d882a2...`, stem file identical, FI whorl heights differ | `compare_inference_path.txt`, `predictions_inference_path.txt`, `steps_inference_path.csv` |
| full path on CPU, run 1 | zip sha256 `d7f851aa...`, differs from the entry | `compare_full_cpu_run1.txt`, `steps_full_cpu_run1.csv` |
| full path on CPU, run 2 | zip sha256 `d7f851aa...`, byte identical to run 1 | `compare_full_cpu_run2.txt`, `steps_full_cpu_run2.csv` |

Inference path in detail. The shipped predictions come from a GPU. Recomputed on CPU:

| predictions | largest difference | median difference |
|-------------|-------------------:|------------------:|
| heat (probability), all 1656 files | 2.24e-05 | 9.46e-11 |
| offset (1 cm bins), `cnnpred` and `mirror` | 0.00195 | 0 |

900 files are equal in every value and 756 are not. Against the entry:

* `stem_references.csv`: identical, all 15179 rows.
* `branch_references.csv`: 3183 rows, as the entry. 1606 rows are identical as text. Every SE and NO
  row is identical. 1577 of 1635 FI rows have another height: median change 0.9 mm, largest 8 mm.
* Whorl F1 of the rebuilt rows against the entry rows, 5 cm matching: FI 1.0000, SE 1.0000,
  NO 1.0000.
* sha256: zip `b7d882a2d183cdece99d0be6a7deb48bd617263edaef708d7c621c575adae139`,
  `branch_references.csv` `3cd68b48b4e250be...`, `stem_references.csv` as the entry.

The FI changes are much larger than the changes in the predictions. FI is the only source whose peak
positions are moved by a localisation model, and that model is refitted in every run on the net
predictions. The tuned settings are the same as in the weights path. We think the refit is the cause
but did not test it on its own.

The full path is deterministic. The two CPU runs give the same zip, the same predictions of all 24
nets (1656 files) and the same tensors in every saved net. It does not give the entry, because the
entry's nets were trained on a GPU (RTX 8000), and training is not bit exact between GPU and CPU. A
net trained on CPU agrees with its GPU twin (same seed and split) at a median heat correlation of
0.70. Two GPU nets with different seeds agree at 0.65. So the CPU nets are as close to the entry as
a reseeded GPU training. Against the entry, the CPU rebuild gives:

* `stem_references.csv`: identical, all 15179 rows (the stem models use no net).
* `branch_references.csv`: 3374 rows against 3183. Whorl F1 of the rebuilt rows against the entry
  rows, 5 cm matching: FI 0.938, SE 0.928, NO 0.865. NO has 196 more whorls, because its tooth
  classifier reads the calibrated net heat.

Everything before the nets is exact too. The 2783 per tree cache files of the data steps are
identical between the two runs, and identical to the files that built the entry, except two member
feature files that differ in the last bit (at most 1.1e-15). We did not run the full path on a GPU
for this review, because none was free. A GPU run with the same card and software may or may not
reproduce the nets bit for bit. The weights path is the only exact route.

## Runtime and disk

CPU, 8 workers for the data steps, 32 cores per net job (`steps_*.csv` per step):

| part | time |
|------|------|
| data steps (version to member_features) | 10.5 to 11 min |
| our nets, per seed (4 nets with views) | 59 to 73 min |
| member nets (12) | 48 to 70 min |
| no_scores, whorls_fise, whorls_no, stem, zip | 6.5 to 7 min |
| full path, steps in sequence as `make reproduce` runs them | 4.1 to 4.9 h |
| full path, the 4 net steps as parallel jobs (`scripts/reproduce.py step <name>`) | about 1 h 55 min |
| weights path, all steps | 16.5 min |
| inference path, all steps (8 cores) | 47 min, of which net inference 26 min |

Disk: data 918 MB (v2) plus the v1 labels, caches about 1 GB, weights tar 245 MB, Python
environment about 6 GB.
