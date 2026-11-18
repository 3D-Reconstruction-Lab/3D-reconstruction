
import torch
import torch.nn as nn
import torch.nn.functional as F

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
        x = self.conv1(features)

        if self.activation:
            x = self.relu(x)

        x = self.conv2(x)

        if self.activation:
            x = self.relu(x)

        return (features + x) * 0.5


class GBottleneck(nn.Module):
    """
    Graph bottleneck block used in Pixel2Mesh.

    Projects input features into a hidden dimension,
    refines them through residual blocks, and produces
    the final output features.
    """

    def __init__(
        self,
        block_num,
        in_dim,
        hidden_dim,
        out_dim,
        adjacency,
        activation=True
    ):
        super().__init__()

        # Project input features into hidden dimension
        self.conv1 = GConv(
            in_dim,
            hidden_dim,
            adjacency
        )

        # Stack residual graph blocks
        self.blocks = nn.Sequential(
            *[
                GResBlock(
                    hidden_dim,
                    adjacency,
                    activation=activation
                )
                for _ in range(block_num)
            ]
        )

        # Project hidden features into output dimension
        self.conv2 = GConv(
            hidden_dim,
            out_dim,
            adjacency
        )

        self.relu = nn.ReLU()
        self.activation = activation

    def forward(self, features):
        # Initial feature projection
        x = self.conv1(features)

        if self.activation:
            x = self.relu(x)

        # Refine features through residual blocks
        x_hidden = self.blocks(x)

        # Produce final output
        x_out = self.conv2(x_hidden)

        return x_out, x_hidden


class GProjection(nn.Module):
    """
    Projects 3D mesh vertices onto image feature maps
    and samples image features at their projected locations.
    """

    def __init__(
        self,
        mesh_pos=(0.0, 0.0, -0.8),
        camera_f=(248.0, 248.0),
        camera_c=(111.5, 111.5)
    ):
        super().__init__()

        # Camera parameters and mesh offset
        self.register_buffer(
            "mesh_pos",
            torch.tensor(mesh_pos, dtype=torch.float32)
        )

        self.register_buffer(
            "camera_f",
            torch.tensor(camera_f, dtype=torch.float32)
        )

        self.register_buffer(
            "camera_c",
            torch.tensor(camera_c, dtype=torch.float32)
        )

    def forward(self, resolution, img_features, vertices):
        """
        Args:
            resolution: (height, width) of input image
            img_features: four feature maps from image encoder
            vertices: (B, N, 3) mesh coordinates

        Returns:
            (B, N, 963) for the VGG feature configuration
        """

        if vertices.ndim != 3 or vertices.shape[-1] != 3:
            raise ValueError("vertices must have shape (B, N, 3)")

        if len(resolution) != 2:
            raise ValueError("resolution must be (height, width)")

        if len(img_features) != 4:
            raise ValueError("Expected four image feature maps")

        height, width = resolution

        if height <= 1 or width <= 1:
            raise ValueError("Image dimensions must be greater than 1")

        batch_size = vertices.shape[0]

        # Shift vertices into camera coordinate space
        positions = vertices + self.mesh_pos

        x = positions[..., 0]
        y = positions[..., 1]
        z = positions[..., 2]

        z = torch.where(z >= 0, z.clamp(min=0.1), z.clamp(max=-0.1))  # 0.1 is a placeholder

        # Calculate image-space coordinates
        half_resolution = vertices.new_tensor([
            (width - 1) / 2,
            (height - 1) / 2
        ])

        camera_c_offset = self.camera_c - half_resolution

        w = (
            -self.camera_f[0] * (x / z)
            + camera_c_offset[0]
        )

        h = (
            self.camera_f[1] * (y / z)
            + camera_c_offset[1]
        )

        # Normalize coordinates to [-1, 1]
        w = torch.clamp(w / half_resolution[0], -1, 1)
        h = torch.clamp(h / half_resolution[1], -1, 1)

        sample_points = torch.stack([w, h], dim=-1)

        # Sample image features at projected vertex locations
        sampled_features = []

        for feature_map in img_features:
            if feature_map.ndim != 4:
                raise ValueError(
                    "Each feature map must have shape (B, C, H, W)"
                )

            if feature_map.shape[0] != batch_size:
                raise ValueError("Feature-map batch size mismatch")

            sampled = F.grid_sample(
                feature_map,
                sample_points.unsqueeze(1),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False
            )

            sampled = sampled.squeeze(2).transpose(1, 2)

            sampled_features.append(sampled)

        # Combine original 3D coordinates with image features
        output = torch.cat(
            [vertices] + sampled_features,
            dim=2
        )

        return output
