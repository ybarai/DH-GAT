"""DH-GAT model implementation."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def pairwise_similarity(h: torch.Tensor, metric: str = "cosine", eps: float = 1e-8) -> torch.Tensor:
    """Compute pairwise node similarity for a batch of node embeddings.

    Args:
        h: Tensor with shape (batch, nodes, dim).
        metric: Currently supports `cosine`.
        eps: Numerical stability constant.
    """
    if metric == "cosine":
        h_norm = F.normalize(h, p=2, dim=-1, eps=eps)
        return torch.bmm(h_norm, h_norm.transpose(1, 2))
    if metric == "dot":
        return torch.bmm(h, h.transpose(1, 2)) / math.sqrt(max(1, h.size(-1)))
    raise ValueError(f"Unsupported similarity metric: {metric}")


def build_dynamic_adjacency(
    h: torch.Tensor,
    top_k: int,
    tau: float,
    add_self_loops: bool = True,
    similarity_metric: str = "cosine",
    eps: float = 1e-8,
    symmetrize: bool = True,
) -> torch.Tensor:
    """Build sparse sample-specific adjacency from hidden node embeddings."""
    batch_size, num_nodes, _ = h.shape
    sim = pairwise_similarity(h, metric=similarity_metric, eps=eps)

    eye = torch.eye(num_nodes, device=h.device, dtype=torch.bool).unsqueeze(0)
    sim = sim.masked_fill(eye, float("-inf"))

    k = min(top_k, num_nodes - 1)
    values, indices = torch.topk(sim, k=k, dim=-1)
    weights = torch.clamp(values - tau, min=0.0)

    # If thresholding removes all neighbours for a row, keep one neighbour so that
    # the graph attention softmax remains well-defined.
    empty_rows = weights.sum(dim=-1) <= 0.0
    if empty_rows.any():
        weights = weights.clone()
        batch_idx, node_idx = torch.where(empty_rows)
        weights[batch_idx, node_idx, 0] = 1.0

    adjacency = torch.zeros((batch_size, num_nodes, num_nodes), device=h.device, dtype=h.dtype)
    adjacency.scatter_(dim=-1, index=indices, src=weights)

    if symmetrize:
        adjacency = torch.maximum(adjacency, adjacency.transpose(1, 2))

    if add_self_loops:
        adjacency = adjacency + torch.eye(num_nodes, device=h.device, dtype=h.dtype).unsqueeze(0)

    return adjacency


class DenseGATBlock(nn.Module):
    """Dense graph attention block using a precomputed adjacency mask."""

    def __init__(
        self,
        dim: int,
        heads: int,
        dropout: float,
        negative_slope: float,
        attn_mask_fill_value: float = -1e4,
    ) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim must be divisible by heads")

        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.negative_slope = negative_slope
        self.attn_mask_fill_value = attn_mask_fill_value

        self.proj = nn.Linear(dim, dim, bias=False)
        self.attn_src = nn.Parameter(torch.empty(heads, self.head_dim))
        self.attn_dst = nn.Parameter(torch.empty(heads, self.head_dim))
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)

    def forward(self, h: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        batch_size, num_nodes, dim = h.shape
        residual = h

        z = self.proj(h).view(batch_size, num_nodes, self.heads, self.head_dim)
        src_score = (z * self.attn_src.view(1, 1, self.heads, self.head_dim)).sum(dim=-1)
        dst_score = (z * self.attn_dst.view(1, 1, self.heads, self.head_dim)).sum(dim=-1)

        src_score = src_score.permute(0, 2, 1)
        dst_score = dst_score.permute(0, 2, 1)
        e = F.leaky_relu(
            src_score.unsqueeze(-1) + dst_score.unsqueeze(-2),
            negative_slope=self.negative_slope,
        )

        mask = (adjacency > 0).unsqueeze(1)
        e = e.masked_fill(~mask, self.attn_mask_fill_value)
        alpha = self.dropout(torch.softmax(e, dim=-1))

        z_heads = z.permute(0, 2, 1, 3)
        out = torch.matmul(alpha, z_heads)
        out = out.permute(0, 2, 1, 3).contiguous().view(batch_size, num_nodes, dim)
        out = self.dropout(F.elu(self.out_proj(out)))

        return self.norm(residual + out)


class DHGAT(nn.Module):
    """Dynamic Hidden Graph Attention Network."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int = 3,
        hidden_dim: int = 128,
        gat_layers: int = 2,
        gat_heads: int = 1,
        dropout: float = 0.3,
        negative_slope: float = 0.2,
        top_k: int = 2,
        tau: float = 0.15,
        similarity_metric: str = "cosine",
        sim_eps: float = 1e-8,
        symmetrize: bool = True,
        self_loops: bool = True,
        rebuild_graph_each_layer: bool = False,
        attn_mask_fill_value: float = -1e4,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.tau = tau
        self.similarity_metric = similarity_metric
        self.sim_eps = sim_eps
        self.symmetrize = symmetrize
        self.self_loops = self_loops
        self.rebuild_graph_each_layer = rebuild_graph_each_layer

        self.input_projection = nn.Linear(in_dim, hidden_dim)
        self.gat_layers = nn.ModuleList(
            [
                DenseGATBlock(
                    dim=hidden_dim,
                    heads=gat_heads,
                    dropout=dropout,
                    negative_slope=negative_slope,
                    attn_mask_fill_value=attn_mask_fill_value,
                )
                for _ in range(gat_layers)
            ]
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def _build_graph(self, h: torch.Tensor) -> torch.Tensor:
        return build_dynamic_adjacency(
            h=h,
            top_k=self.top_k,
            tau=self.tau,
            add_self_loops=self.self_loops,
            similarity_metric=self.similarity_metric,
            eps=self.sim_eps,
            symmetrize=self.symmetrize,
        )

    @staticmethod
    def _meanmax_pool(h: torch.Tensor) -> torch.Tensor:
        return torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, channels, features_per_channel)
        h = self.input_projection(x)
        adjacency = self._build_graph(h)

        for layer in self.gat_layers:
            h = layer(h, adjacency)
            if self.rebuild_graph_each_layer:
                adjacency = self._build_graph(h)

        z = self._meanmax_pool(h)
        return self.classifier(z)
