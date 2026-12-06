"""
Network pieces, written in plain PyTorch (no graph library needed).

  GraphSAGE        mean-aggregator encoder, one vector per node
  mlp              the head that turns an edge vector into a score
  mean_adjacency   row-normalised adjacency: (A_mean @ h)[v] is the mean over v's neighbours
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SAGELayer(nn.Module):
    """h_v' = W [h_v , mean of h_u over the neighbours u of v]   (Hamilton et al., 2017)"""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(2 * in_dim, out_dim)

    def forward(self, h, adj_mean):
        return self.linear(torch.cat([h, adj_mean @ h], dim=1))


class GraphSAGE(nn.Module):
    """Stack of SAGE layers; LeakyReLU and dropout between layers, none after the last."""

    def __init__(self, in_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * num_layers
        self.layers = nn.ModuleList(SAGELayer(dims[i], dims[i + 1]) for i in range(num_layers))
        self.dropout = dropout

    def forward(self, x, adj_mean):
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h, adj_mean)
            if i < len(self.layers) - 1:
                h = F.leaky_relu(h, 0.1)
                h = F.dropout(h, self.dropout, self.training)
        return h


def mlp(in_dim, hidden_dim, out_dim, num_layers, dropout):
    """num_layers hidden layers (Linear, LeakyReLU, Dropout), then a plain Linear output."""
    layers, d = [], in_dim
    for _ in range(num_layers):
        layers += [nn.Linear(d, hidden_dim), nn.LeakyReLU(0.1), nn.Dropout(dropout)]
        d = hidden_dim
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


def mean_adjacency(edges, num_nodes):
    """Dense adjacency matrix with each row divided by the node's degree."""
    A = torch.zeros(num_nodes, num_nodes)
    e = torch.as_tensor(edges, dtype=torch.long)
    A[e[:, 0], e[:, 1]] = 1.0
    A[e[:, 1], e[:, 0]] = 1.0
    deg = A.sum(1, keepdim=True).clamp(min=1)
    return A / deg
