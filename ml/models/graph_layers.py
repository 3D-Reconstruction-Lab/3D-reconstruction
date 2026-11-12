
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

class GConv(nn.Module):
    """
    Graph convolution layer used in Pixel2Mesh.

    Aggregates transformed features from neighboring vertices
    and combines them with transformed self-features.
    """

    def __init__(self, in_features, out_features, adjacency):
        super().__init__()

        self.register_buffer("adjacency", adjacency.coalesce())

        self.neighbor_weight = nn.Parameter(
            torch.empty(in_features, out_features)
        )

        self.self_weight = nn.Parameter(
            torch.empty(in_features, out_features)
        )

        self.bias = nn.Parameter(
            torch.zeros(out_features)
        )

        nn.init.xavier_uniform_(self.neighbor_weight)
        nn.init.xavier_uniform_(self.self_weight)

    def forward(self, features):
        neighbor_features = torch.matmul(
            features, self.neighbor_weight
        )

        self_features = torch.matmul(
            features, self.self_weight
        )

        batch_size, num_vertices, out_features = neighbor_features.shape

        # Reshape so sparse matrix multiplication handles all batches.
        neighbor_features = (
            neighbor_features
            .permute(1, 0, 2)
            .reshape(num_vertices, batch_size * out_features)
        )

        aggregated = torch.sparse.mm(
            self.adjacency,
            neighbor_features
        )

        aggregated = (
            aggregated
            .reshape(num_vertices, batch_size, out_features)
            .permute(1, 0, 2)
        )

        return aggregated + self_features + self.bias

class GResBlock(nn.Module):
    """
    Graph Residual Block.

    Applies two graph convolutions and combines
    their output with the original input.
    """

    def __init__(self, feature_dim, adjacency, activation=True):
        super().__init__()

        self.conv1 = GConv(
            feature_dim,
            feature_dim,
            adjacency
        )

        self.conv2 = GConv(
            feature_dim,
            feature_dim,
            adjacency
        )

        self.relu = nn.ReLU()
        self.activation = activation

    def forward(self, features):
        # First graph convolution
        x = self.conv1(features)
        x = self.relu(x)

        # Second graph convolution
        x = self.conv2(x)

        # Residual connection
        x = (features + x) * 0.5

        # Optional final activation
        if self.activation:
            x = self.relu(x)

        return x
