"""
Ranking metrics, computed per graph and then averaged over graphs.

  mAP@k   are the true top-k edges found, and how early? (main metric of the base paper)
  NDCG@k  each pick earns its true reduction, so nearly-best edges get partial credit
"""
import numpy as np


def relevant_set(true_values, k):
    """True top-k edges; edges tied with the k-th one count as well."""
    kth = np.sort(true_values)[::-1][k - 1]
    return true_values >= kth


def average_precision_at_k(pred_order, true_values, k):
    """AP@k = (1/k) * sum_{j<=k} P@j * rel(j), where rel(j) says whether the model's
    j-th edge is in the true top k and P@j is the share of relevant edges in its first j."""
    rel = relevant_set(true_values, k)[pred_order[:k]].astype(float)
    precision_at_j = np.cumsum(rel) / np.arange(1, k + 1)
    return float((precision_at_j * rel).sum() / k)


def ndcg_at_k(pred_order, true_values, k):
    """Sum of true reductions of the model's first k edges, discounted by log2(j + 1),
    divided by the same sum for the perfect order."""
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (true_values[pred_order[:k]] * disc).sum()
    idcg = (np.sort(true_values)[::-1][:k] * disc).sum()
    return float(dcg / idcg)
