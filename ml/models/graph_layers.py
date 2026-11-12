
import torch
import torch.nn as nn


class GUnpooling(nn.Module):
    """
    Increase mesh resolution by adding midpoint features
    for the supplied pairs of connected vertices.

    Input shape:  [batch_size, num_vertices, channels]
    Output shape: [batch_size, num_vertices + num_edges, channels]
    """

    def __init__(self, unpool_edges, in_num):
        super().__init__()

        edges = torch.as_tensor(
            unpool_edges, dtype=torch.long
        )

        if edges.ndim != 2 or edges.shape[1] != 2:
            raise ValueError("unpool_edges must have shape (E, 2)")

        if edges.numel() and (
            edges.min() < 0 or edges.max() >= in_num
        ):
            raise ValueError("Unpool edge index outside input vertex range.")

        self.register_buffer("unpool_edges", edges)

        self.in_num = in_num
        self.out_num = in_num + edges.shape[0]

    def forward(self, features):
        if features.ndim != 3:
            raise ValueError(
                "Expected features with shape (B, V, C)"
            )

        if features.shape[1] != self.in_num:
            raise ValueError(
                f"Expected {self.in_num} vertices, "
                f"received {features.shape[1]}"
            )

        # Select the two endpoint features for every edge.
        edge_features = features[:, self.unpool_edges, :]

        # Average the endpoint features to create new features.
        new_features = edge_features.mean(dim=2)

        # Append the new features to the original features.
        return torch.cat([features, new_features], dim=1)
