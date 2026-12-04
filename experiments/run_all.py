"""
Re-run every experiment behind the presentation, in order, from the repository root:

    python experiments/run_all.py                    # everything except the optional big-graph group
    python experiments/run_all.py --list             # show all steps with their numbers
    python experiments/run_all.py --only v2 ba       # only some groups
    python experiments/run_all.py --from 12          # restart from step 12 (e.g. after a crash)
    python experiments/run_all.py --with-big         # also the big-graph / real-network tests

Groups (in run order):
    data    paper-style dataset (240 graphs) used by later steps
    v2      version 2 baselines (the "Version 2" columns on the slides)
    final   the clean version 3 model in v3/ (train + evaluate): the headline numbers
    ba      version 3 experiments on BA graphs: classes vs one score, what helped, metrics, timing, anomaly
    paper   version 3 per graph type on the paper-style dataset
    big     (optional) bigger BA graphs and real networks

Each step is one Python command; a failed step is reported and the run continues.
A log of everything is written to experiments/run_all.log.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
V2, V3 = "experiments/version2", "experiments/version3"

# Version 2 final settings (experiments/version2/RESULTS.md, run E31)
V2_OPT = {"select_metric": "map10+map50", "label_bands": [0.1, 0.02], "train_mode": "two_stage",
          "stage2_freeze": "none", "stage2_lr_factor": 0.3, "batch_size": 500,
          "edge_feature_set": ["dist", "common_neighbors", "jaccard", "adamic_adar", "closeness_gap",
                               "closeness_minmax", "degree_minmax"]}
V2_PAPER_OPT = {**V2_OPT, "split": [153, 39, 48]}

LGB = {"n_extra": 0, "seeds": [0, 1, 2], "neg_per_graph": 4000, "extra_type": "ba", "extra_n": 200,
       "lr": 0.05, "leaves": 31, "rounds": 2000}
GBM = {  # LightGBM: what the model should predict, which clues matter
    "G01_v2feats_binary": {"blocks": ["xn", "xe"], "obj": "binary"},
    "G02_all_binary": {"blocks": ["xn", "xe", "xp"], "obj": "binary"},
    "G03_all_multiclass": {"blocks": ["xn", "xe", "xp"], "obj": "multiclass"},
    "G04_all_regression": {"blocks": ["xn", "xe", "xp"], "obj": "regression"},
    "G05_all_lambdarank": {"blocks": ["xn", "xe", "xp"], "obj": "lambdarank"},
    "G06_reg_v2feats": {"blocks": ["xn", "xe"], "obj": "regression"},
    "G07_reg_paironly": {"blocks": ["xp"], "obj": "regression"},
    "G08_reg_edge_pair": {"blocks": ["xe", "xp"], "obj": "regression"},
    "G09_reg_allrows": {"blocks": ["xn", "xe", "xp"], "obj": "regression", "neg_per_graph": 100000},
    "G10_reg_extra50": {"blocks": ["xn", "xe", "xp"], "obj": "regression", "n_extra": 50},
    "G11_reg_extra150": {"blocks": ["xn", "xe", "xp"], "obj": "regression", "n_extra": 150},
    "G12_reg_extra300": {"blocks": ["xn", "xe", "xp"], "obj": "regression", "n_extra": 300},
    "G13_reg_weighttop": {"blocks": ["xn", "xe", "xp"], "obj": "regression", "weight_top": 2},
    "G14_regrank": {"blocks": ["xn", "xe", "xp"], "obj": "regression_rank"},
    "G15_reg_leaves63": {"blocks": ["xn", "xe", "xp"], "obj": "regression", "leaves": 63},
    "G16_reg_huber": {"blocks": ["xn", "xe", "xp"], "obj": "regression", "loss": "huber"},
    "G17_reg_wt_extra300": {"blocks": ["xn", "xe", "xp"], "obj": "regression", "n_extra": 300, "weight_top": 2},
    "G18_reg_wt_anomfeat": {"blocks": ["xn", "xe", "xp", "xa"], "obj": "regression", "weight_top": 2},
}
H64 = {"weight_top": 2, "hidden": 64}
X300 = {"n_extra": 300, "graphs_per_epoch": 40}
GNN = {  # GNN variants, one change at a time ("what helped" slide)
    "N01_reg_xe_xp": {},
    "N02_mlp_only": {"no_gnn": True},
    "N03_reg_wtop2": {"weight_top": 2},
    "N04_reg_triplet": {"loss": "reg+triplet"},
    "N05_reg_xe_only": {"edge_blocks": ["xe"]},
    "N06_triplet_xe_xp": {"loss": "triplet"},
    "N07_wtop2_extra300": {"weight_top": 2, **X300},
    "N08_wtop2_extra300_long": {"weight_top": 2, **X300, "patience": 40, "epochs": 250},
    "N09_wtop2_hist": {"weight_top": 2, "edge_blocks": ["xe", "xp", "xh"]},
    "N10_wtop2_h64": H64,
    "N11_h64_extra300": {**H64, **X300},
    "N12_h64_extra300_hist": {**H64, **X300, "edge_blocks": ["xe", "xp", "xh"]},
    "N13_final_5seeds": {**H64, **X300, "edge_blocks": ["xe", "xp", "xh"], "seeds": [0, 1, 2, 3, 4]},
    "N14_mixed_types": {**H64, "n_extra": 150, "graphs_per_epoch": 40, "edge_blocks": ["xe", "xp", "xh"],
                        "extra_sets": [["er", 60, 200], ["ktree", 60, 200], ["random_tree", 60, 200], ["ba", 20, 400]]},
}
REAL = ["maayan_pdzbase", "chicagoroad", "euroroad", "arenas_email", "maayan_faa", "usflights", "petster", "ucsocial"]


def py(script, *args):
    return [sys.executable, script] + [a if isinstance(a, str) else json.dumps(a) for a in args]


STEPS = [  # (group, description, command, extra environment)
    ("data", "paper-style dataset (240 graphs) + version 2 copy in experiments/data_paper", py(f"{V3}/paper_data.py"), {}),
    ("v2", "version 2 final model E31 (5 seeds) on the 20 original graphs", py(f"{V2}/lab.py", "E31_batch500", V2_OPT, "final", "0,1,2,3,4"), {"RERUN": "1"}),
    ("v2", "version 2 on the paper-style dataset", py(f"{V2}/lab.py", "P_v2", V2_PAPER_OPT, "paper", "0"), {"RERUN": "1", "DATA_DIR": "experiments/data_paper"}),
    ("v2", "version 2 results table (version2/results.csv)", py(f"{V2}/report.py"), {}),
    ("final", "clean version 3 model, BA (5 seeds) -> v3/results/final_ba", py("v3/train.py", "ba"), {}),
    ("final", "clean version 3 model, paper-style (3 seeds) -> v3/results/final_paper", py("v3/train.py", "paper"), {}),
    ("final", "evaluate final BA model (headline numbers)", py("v3/evaluate.py", "ba"), {}),
    ("final", "evaluate final paper-style model (per graph type)", py("v3/evaluate.py", "paper"), {}),
]
STEPS += [("ba", f"LightGBM {n}", py(f"{V3}/gbm.py", n, {**LGB, **o}), {}) for n, o in GBM.items()]
STEPS += [("ba", f"GNN {n}", py(f"{V3}/gnn3.py", n, o), {}) for n, o in GNN.items()]
STEPS += [
    ("ba", "ensembles of saved GNN runs", py(f"{V3}/ens.py", "N10_wtop2_h64"), {}),
    ("ba", "ensembles of saved GNN runs", py(f"{V3}/ens.py", "N10_wtop2_h64", "N07_wtop2_extra300", "N09_wtop2_hist"), {}),
    ("ba", "ensemble of the 5 final runs", py(f"{V3}/ens.py", "N13_final_5seeds"), {}),
    ("ba", "version 2 + simple rules on the 4 original test graphs", py(f"{V3}/ref.py"), {}),
    ("ba", "version 2 + simple rules on 50 new test graphs", py(f"{V3}/ref50.py"), {}),
    ("ba", "NDCG@10/@50, version 2 vs 3", py(f"{V3}/ndcg.py"), {}),
    ("ba", "mAP@5/@10/@50, version 2 vs 3", py(f"{V3}/map5.py"), {}),
    ("ba", "classifier accuracy: version 2 head vs version 3 cut into classes", py(f"{V3}/cls_compare.py"), {}),
    ("ba", "accuracy on train / val / test at the end of training", py(f"{V3}/endtrain.py"), {}),
    ("ba", "worked mAP@10 example (test graph 16)", py(f"{V3}/metric_example.py"), {}),
    ("ba", "timing of every part per graph", py(f"{V3}/timing.py"), {}),
    ("ba", "anomaly detection experiments", py(f"{V3}/anomaly.py"), {}),
    ("ba", "generalisation of the final model (BA-500, ER, trees)", py(f"{V3}/gen.py", "N13_final_5seeds"), {}),
    ("ba", "generalisation of the mixed-types model", py(f"{V3}/gen.py", "N14_mixed_types"), {}),
    ("ba", "version 2 on the generalisation test sets", py(f"{V3}/ref_gen.py"), {}),
    ("paper", "version 3, paper-style training set only", py(f"{V3}/gnn_paper.py", "P_v3", {}), {}),
    ("paper", "version 3 + extra trees and paths (reported)", py(f"{V3}/gnn_paper.py", "P_v3_moretreepath", {"extra": {"trees": True, "paths": True}}), {}),
    ("paper", "version 3 + extra trees/paths + 400 BA + 400 ER", py(f"{V3}/gnn_paper.py", "P_v3_5x", {"extra": {"n_ba": 400, "n_er": 400, "trees": True, "paths": True}}), {}),
    ("paper", "version 2 + simple rule per graph type", py(f"{V3}/eval_v2_paper.py", V2_PAPER_OPT), {"V2SEEDS": "0"}),
    ("paper", "classifier accuracy per graph type", py(f"{V3}/pertype_acc.py", "P_v3_moretreepath"), {}),
    ("big", "exact answers for 8 real networks", py(f"{V3}/gt_real.py", *REAL), {}),
    ("big", "GNN with sampled clues for big graphs (N15)", py(f"{V3}/gnn3.py", "N15_sampled_R128", {**H64, **X300, "edge_blocks": ["xs"]}), {}),
    ("big", "N15 on BA-1000", py(f"{V3}/scale_eval.py", "N15_sampled_R128", "ba", "1000", "2"), {}),
    ("big", "N15 on 8 real networks", py(f"{V3}/scale_eval.py", "N15_sampled_R128", "real", *REAL), {}),
    ("big", "N15 on BA-2000", py(f"{V3}/scale_eval.py", "N15_sampled_R128", "ba", "2000", "1"), {}),
    ("big", "single clues on big / real graphs", py(f"{V3}/diag.py", *REAL), {}),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs="+", choices=["data", "v2", "final", "ba", "paper", "big"])
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--with-big", action="store_true")
    a = ap.parse_args()
    groups = set(a.only) if a.only else {"data", "v2", "final", "ba", "paper"} | ({"big"} if a.with_big else set())
    todo = [(i, s) for i, s in enumerate(STEPS, 1) if s[0] in groups and i >= a.start]
    if a.list:
        for i, (g, d, cmd, _) in enumerate(STEPS, 1):
            print(f"{i:3d}  [{g:5s}] {d}")
        return
    log = open(os.path.join(HERE, "run_all.log"), "a", encoding="utf-8")
    failed = []
    t_all = time.time()
    for i, (g, desc, cmd, env) in todo:
        line = f"[{time.strftime('%H:%M:%S')}] step {i}/{len(STEPS)} [{g}] {desc}"
        print(line, flush=True); log.write(line + "\n   " + " ".join(cmd[1:]) + "\n"); log.flush()
        t0 = time.time()
        r = subprocess.run(cmd, cwd=REPO, env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT)
        msg = f"    {'ok' if r.returncode == 0 else 'FAILED (see run_all.log)'} in {(time.time() - t0) / 60:.1f} min"
        print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if r.returncode:
            failed.append(i)
    print(f"done in {(time.time() - t_all) / 3600:.1f} h; failed steps: {failed or 'none'}")


if __name__ == "__main__":
    main()
