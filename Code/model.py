import torch
import torch.nn as nn
import torch.nn.functional as F


class SCNLayer(nn.Module):
    def __init__(self, max_order, hidden_dim, alpha=0.5, dropout=0.1):
        super().__init__()
        self.max_order = max_order
        self.alpha = alpha
        self.proj = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim)
            for _ in range(max_order + 1)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, incidence):
        y = [self.proj[k](x[k]) for k in range(self.max_order + 1)]
        out = []

        for p in range(self.max_order + 1):
            same = torch.zeros_like(y[p])
            cross = torch.zeros_like(y[p])

            for q in range(p + 1, self.max_order + 1):
                a_pq = incidence[(p, q)]
                same = same + a_pq @ (a_pq.t() @ y[p])
                cross = cross + a_pq @ y[q]

            for q in range(p):
                a_qp = incidence[(q, p)]
                same = same + a_qp.t() @ (a_qp @ y[p])
                cross = cross + a_qp.t() @ y[q]

            h = F.relu(self.alpha * same + (1.0 - self.alpha) * cross)
            out.append(self.dropout(h))

        return out


class BoundaryFillingDecoder(nn.Module):
    def __init__(self, hidden_dim, num_faces, num_heads=4, dropout=0.1):
        super().__init__()
        self.pos_embedding = nn.Embedding(num_faces + 1, hidden_dim)
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, boundary, positions=None):
        batch_size, num_faces, hidden_dim = boundary.shape
        positions = torch.arange(
            num_faces, device=boundary.device
        ).unsqueeze(0).expand(batch_size, -1)
        h = self.norm(boundary + self.pos_embedding(positions))
        query = self.query_proj(h.mean(dim=1, keepdim=True))
        attn_out, attn_weights = self.attention(query, h, h)
        residual = self.mlp(attn_out.squeeze(1)).squeeze(-1)
        return residual, attn_weights.squeeze(1)


class InductiveSCNEncoder(nn.Module):
    def __init__(
        self,
        max_order,
        n_nodes,
        hidden_dim=64,
        num_layers=3,
        alpha=0.5,
        dropout=0.1,
    ):
        super().__init__()
        self.max_order = max_order
        self.node_emb = nn.Embedding(n_nodes, hidden_dim)
        nn.init.normal_(self.node_emb.weight, std=0.1)

        self.init_proj = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim)
            for _ in range(max_order + 1)
        ])
        self.init_norm = nn.ModuleList([
            nn.LayerNorm(hidden_dim)
            for _ in range(max_order + 1)
        ])
        self.layers = nn.ModuleList([
            SCNLayer(max_order, hidden_dim, alpha, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, incidence):
        x = [self.node_emb.weight]
        for k in range(1, self.max_order + 1):
            agg = torch.sparse.mm(
                incidence[(k - 1, k)].t(),
                x[k - 1],
            )
            h = self.init_proj[k](agg)
            x.append(self.init_norm[k](h))

        for layer in self.layers:
            x = layer(x, incidence)
        return x


class SCNLPInductive(nn.Module):
    def __init__(
        self,
        max_order,
        n_nodes,
        hidden_dim=64,
        num_layers=3,
        alpha=0.5,
        dropout=0.1,
        num_heads=4,
        pred_order=2,
    ):
        super().__init__()
        self.encoder = InductiveSCNEncoder(
            max_order,
            n_nodes,
            hidden_dim,
            num_layers,
            alpha,
            dropout,
        )
        self.decoder = BoundaryFillingDecoder(
            hidden_dim,
            num_faces=pred_order + 1,
            num_heads=num_heads,
            dropout=dropout,
        )
