# GNN Link Prediction for Minimizing Average Betweenness

B.Tech. project. Given a connected network, which **single new edge** lowers the
**average betweenness centrality** of the network the most?

The project adapts the approach of Aashish et al., *Deep Learning based Link Prediction
for Minimizing Maximum Betweenness*, from maximum to average betweenness. The final
model (version 3) combines two parts:

1. a **fast exact method** that computes the true reduction of any candidate edge by
   looking only at the node pairs that can actually get closer, and
2. a **GraphSAGE + MLP** model that scores every candidate edge, after which the best
   100 are checked exactly.

On 50 Barabási–Albert graphs (200 nodes) that were never used in training, the model
reaches **mAP@10 = 0.845**, and **0.999** after the exact check of its top 100.

---

## 1. Setup

Python 3.10 or newer. Everything runs on a normal CPU; no GPU is needed.

```bash
pip install -r requirements.txt
```

`numba` is optional but strongly recommended: without it the exact method falls back to
plain NumPy and is much slower.

## 2. Quick start

```bash
# rank the candidate edges of an example graph and check the ranking against the exact answer
python predict.py examples/ba_200.txt --check

# exact answer only (no model)
python predict.py examples/ba_200.txt --exact

# reproduce the main results with the saved models (no training)
python v3/evaluate.py ba        # 4 original + 50 new BA-200 test graphs, about 1-2 min
python v3/evaluate.py paper     # paper-style dataset, results per graph type, about 5 min

# train the models again from scratch
python v3/train.py ba           # 5 seeds, about 15 min
python v3/train.py paper        # 3 seeds, about 30 min
```

The first run of `evaluate.py` / `train.py` builds the graph data (exact labels and clues)
and caches it in `v3/cache/`, so later runs are faster.

## 3. Testing on your own graphs: `predict.py`

```bash
python predict.py GRAPH [--top 10] [--shortlist 100] [--models ba|paper] [--check] [--exact] [--out ranking.csv]
```

**Input.** An edge list with one edge per line (`u v` or `u,v`; lines starting with `#`
are skipped, extra columns such as weights are ignored), or a `.graphml`, `.gml` or
`.gexf` file. Node names can be numbers or strings. The graph is treated as undirected
and unweighted. If it is not connected, the largest connected component is used, since
betweenness and distances are only defined within a component.

**What it does.**

1. Computes the distance matrix, the candidate edges (all unconnected node pairs), the
   4 node features and the 24 clues per candidate edge.
2. Scores every candidate with the saved models (the average of the 5 BA models by
   default, or the 3 paper-style models with `--models paper`).
3. Computes the **exact** reduction of the best `--shortlist` edges and prints the top
   `--top` of them, ordered by their exact value.

**Options.**

| Option | Meaning |
|---|---|
| `--top K` | number of edges to print (default 10) |
| `--shortlist K` | how many of the model's best edges get the exact check (default 100) |
| `--models ba` / `paper` | models trained on BA-200 graphs (default) or on the paper-style mix of BA, ER, tree and path graphs |
| `--check` | also computes the exact reduction of **every** candidate and reports mAP@10, mAP@50, NDCG@10 of the model, and where the true best edge appears in its ranking |
| `--exact` | skips the model and ranks every candidate by its exact reduction (the true answer) |
| `--out FILE` | saves the ranked shortlist (or all candidates with `--check` / `--exact`) as CSV |

**Example output** (`python predict.py examples/ba_200.txt --check`):

```
graph: 200 nodes, 591 edges, 19,309 candidate edges, average betweenness 0.009089
scored with 5 saved model(s) in 0.24 s; exact check of the top 100 in 0.004 s

rank  edge                     hops saved     reduction  new avg. betweenness
   1  0 - 151                         187     4.746e-05              0.009041
   2  0 - 181                         183     4.644e-05              0.009042
   ...
check against the exact reduction of all 19,309 candidates (0.01 s):
  model alone           mAP@10 0.900   mAP@50 0.937   NDCG@10 0.997
  with the exact check  mAP@10 1.000   mAP@50 1.000   (shortlist of 100)
  true top 10 inside the model's top 100: 100%
  the true best edge is at position 1 of the model's ranking
```

The reductions printed for the shortlist are always exact (they match recomputing the
betweenness with NetworkX). The model only decides which edges enter the shortlist.

**What to expect on other graphs.** Measured on a laptop-class CPU with `--check`:

| Graph | Time | Memory | Model alone, mAP@10 | After exact check of top 100 |
|---|---|---|---|---|
| BA, 200 nodes | 2 s | < 1 GB | 0.90 | 1.00 |
| ER, 150 nodes (`--models paper`) | 2 s | < 1 GB | 0.79 | 1.00 |
| BA, 1,000 nodes | 40 s | 1.8 GB | 0.70 | 1.00 |
| BA, 2,000 nodes | 4.5 min | 4.8 GB | 0.03 | 0.30 |

- The models were trained on graphs with about 150-250 nodes and work best near that
  size, on scale-free (BA-like) graphs. For other graph types use `--models paper`.
- Up to about 1,000 nodes the exact check of the top 100 still recovers the true top 10.
  Beyond that the learned ranking degrades, because the model has never seen graphs
  that large.
- `--exact` gives the true ranking for any connected graph that fits in memory
  (2,000 nodes: 18 s). Memory grows with n², so graphs with more than a few thousand
  nodes need a lot of RAM.

## 4. How it works

**Betweenness as distances.** Every shortest path between s and t passes through
d(s,t) − 1 inner nodes, so the total betweenness equals the sum of (d(s,t) − 1) over all
pairs. Adding an edge (u, v) therefore lowers it by the number of hops it saves:

    reduction(u, v) = c_n · Σ_{s<t} [ d(s,t) − d_{G+(u,v)}(s,t) ],    c_n = 2 / (n (n−1)(n−2))

**Exact method** (`src/fastgain.py`). A trip s → t can only become shorter through the
new edge if s is at least 2 hops closer to u than to v, and t at least 2 hops closer to v
than to u (Parotsidis, Pitoura and Tsaparas, 2015). Only pairs across these two groups are
checked, which is about 0.2% of all pairs on BA-200 graphs. Compiled with numba, all
19,309 candidates of a 200-node graph take 0.006 s.

**Inputs to the model.**
- 4 features per node: log-degree, clustering, closeness, core number.
- 24 clues per candidate edge:
  - 9 classic clues: distance, common neighbours, Jaccard, Adamic–Adar, closeness gap,
    closeness min/max, degree min/max;
  - 7 clues from the two groups above: group sizes, their product, hops saved on each
    side, a quick partial count and an upper bound on the gain;
  - 8 histogram clues: how many nodes save 1, 2, 3 and 4+ hops on each side.

**Model** (`src/model.py`, `v3/train.py`, about 35,000 weights). A 3-layer GraphSAGE
encoder (width 64, mean aggregation) gives each node a vector h. A candidate edge is
described by [h_u + h_v, |h_u − h_v|, its 24 clues] (152 numbers) and an MLP
(152 → 64 → 64 → 64 → 1) turns this into one score.

**Training.** The target is log(reduction / best reduction in the graph), standardised
within each graph. The loss is a weighted squared error in which edges in the top 10%,
2%, 0.5% and 0.1% get weights 3, 5, 7 and 9. Each graph contributes all its top-10% edges
and 4,000 others per epoch, in batches of 500, with Adam (learning rate 0.003) and early
stopping on the validation mAP.

**Prediction.** Score all candidates, keep the best 100, compute their exact reduction
and re-sort them.

## 5. Results

Main dataset: Barabási–Albert graphs with 200 nodes (m = 3). Training: 14 original + 300
generated graphs; validation: 2; test: 4 original + 50 new graphs. Mean of 5 trained models.

| Test set | mAP@5 | mAP@10 | mAP@50 | NDCG@10 | mAP@10 after exact check |
|---|---|---|---|---|---|
| 4 original test graphs | 0.828 | 0.806 | 0.905 | 0.992 | 1.000 |
| 50 new graphs | 0.843 | **0.845** | 0.884 | 0.991 | **0.999** |

Paper-style dataset (the graph mix of the base paper's Table 1), mAP@10 per graph type:

| BA (20 test graphs) | ER (20) | Trees (6) |
|---|---|---|
| 0.878 | 0.797 | 1.000 |

Progress over the three versions of the project (same 4 test graphs, mAP@10):

| Version 1 | Version 2 | Version 3 |
|---|---|---|
| 0.449 | 0.538 | 0.806 |

The metrics are explained in `v3/METRICS.md`. The report describes versions 1 and 2 in
detail.

## 6. Files

```
predict.py            run the saved models on any graph file (section 3)
requirements.txt
examples/             two small example graphs (BA, 200 nodes; ER, 150 nodes)
data/                 the 20 original BA-200 graphs with their exact reductions
src/
  fastgain.py         exact reduction of every candidate edge + affected-set clues
  features.py         distance matrix, node features, classic edge clues
  model.py            GraphSAGE encoder, MLP head, mean adjacency
  metrics.py          mAP@k and NDCG@k
  graph_generation.py random BA / ER / tree / path graphs
  data_io.py          loads data/
v3/
  common.py           builds the data of each graph (labels + 24 clues), target, evaluation
  train.py            the full model and the training loop
  evaluate.py         evaluates the saved models
  paper_data.py       the paper-style dataset (240 graphs + extra training trees and paths)
  METRICS.md          definitions of all reported metrics
  results/            saved models (final_ba__s0-4.pt, final_paper__s0-2.pt) and their results
```

## References

1. Aashish, P. Diwakar, V. N. Kotyada, R. R. Singh, S. Pramanik. *Deep Learning based Link
   Prediction for Minimizing Maximum Betweenness.*
2. N. Parotsidis, E. Pitoura, P. Tsaparas. *Selecting shortcuts for a smaller world.* SIAM
   International Conference on Data Mining, 2015.
3. W. Hamilton, R. Ying, J. Leskovec. *Inductive Representation Learning on Large Graphs.*
   NeurIPS, 2017.
4. U. Brandes. *A faster algorithm for betweenness centrality.* Journal of Mathematical
   Sociology, 2001.
5. A.-L. Barabási, R. Albert. *Emergence of scaling in random networks.* Science, 1999.
