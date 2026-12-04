# Experiments (to reproduce every result in the presentation)

**You do not need this folder to understand the method.** The main code is in `../src/` and `../v3/`.
This folder holds the research scripts that produced the comparison tables on the slides: version 2 baselines, ablations, LightGBM, anomaly detection, timing, the paper-style dataset and the big-graph tests.

## Run everything

From the repository root:

```bash
pip install -r requirements.txt -r experiments/requirements.txt
python experiments/run_all.py --list        # all 66 steps, in order (6 optional big-graph ones)
python experiments/run_all.py               # run them all (several hours; log in experiments/run_all.log)
python experiments/run_all.py --from 27     # continue from a step after a crash
python experiments/run_all.py --only final  # just the main version 3 model (train + evaluate)
python experiments/run_all.py --with-big    # also the optional big-graph / real-network tests
```

The first run also builds the cached graph records (exact reductions + clues), so it is the slowest.

## Folder layout

```
experiments/
  run_all.py       runs every step below in the right order
  requirements.txt extra packages (LightGBM, scikit-learn, matplotlib, rdata)
  src/             full research library (a superset of ../src: also version 2's trainer, losses, baselines, ...)
  version2/        version 2 pipeline + its experiment harness (lab.py), saved models, runs and RESULTS.md
  version3/        version 3 experiment scripts, results/ (one JSON per experiment) and RESULTS_v3.md (full log)
  data_real/raw/   8 real networks used by the big-graph tests
```

`src/` here is a frozen copy of the research code, so the experiment scripts run exactly as they did. The main code in `../src/` is the trimmed version of it.

## Which script produced which slide

| Slide / result | Script(s) in `version3/` (or `version2/`) | Output in `version3/results/` |
|---|---|---|
| Headline numbers, version 3 | `../v3/train.py`, `../v3/evaluate.py` | `../v3/results/final_*.json` |
| "Version 2" columns (BA) | `version2/lab.py` (E31), `ref.py`, `ref50.py` | `ref.json`, `ref50.json` |
| mAP@5, NDCG | `map5.py`, `ndcg.py` | `map5_50.json`, `ndcg50.json` |
| Fast exact method: timing | `timing.py` | `timing.json` |
| New clues are the biggest gain; what helped (one change at a time) | `gnn3.py` N01–N13 | `N*.json` |
| One score vs classes (binary, 3-class, LambdaMART, regression) | `gbm.py` G01–G18 | `G*.json` |
| Balanced accuracy 0.92 vs 0.67 | `cls_compare.py` | printed |
| mAP@10 worked example (test graph 16) | `metric_example.py` | printed |
| Paper-style dataset, per graph type | `paper_data.py`, `gnn_paper.py` P_v3*, `eval_v2_paper.py` (version 2) | `P_*.json` |
| Did not help: anomaly detection | `anomaly.py` | `anomaly.json` |
| Did not help: triplet / Huber / rank target / mixed types | `gnn3.py` N04, N06, N14; `gbm.py` G14–G16 | `N*.json`, `G*.json` |
| Did not help: bigger graphs, real networks | `gen.py`, `ref_gen.py`, `gt_real.py`, `scale_eval.py`, `diag.py` | `gen_*.json`, `scale_*.json` |

Every number is explained in `version3/RESULTS_v3.md` (version 3) and `version2/RESULTS.md` (version 2).
