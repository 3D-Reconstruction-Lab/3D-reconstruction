
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.models.graph_layers import (
    GConv,
    GUnpooling,
    GBottleneck,
    GProjection,
)

from ml.models.vgg_encoder import VGG16P2M, VGG16PretrainedP2M


class P2MModel(nn.Module):
    """
    Three-stage Pixel2Mesh reconstruction network.

    Mesh resolutions:
        Stage 1: 156 vertices
        Stage 2: 618 vertices
        Stage 3: 2466 vertices
    """

    def __init__(
        self,
        topology,
        hidden_dim=192,
        num_blocks=6,
        mesh_pos=(0.0, 0.0, -0.8),
        gconv_activation=True,
        encoder_type="custom",
        pretrained_encoder=False,
    ):
        super().__init__()

        # 1. Image encoder (defaults to original VGG16P2M for V1 compatibility)
        self.encoder_type = encoder_type
        if encoder_type == "custom":
            self.encoder = VGG16P2M()
        elif encoder_type == "vgg16_pretrained":
            self.encoder = VGG16PretrainedP2M(pretrained=pretrained_encoder)
        else:
            raise ValueError(f"Unsupported encoder_type: {encoder_type!r}")

        # 2. Image-to-mesh feature projection
        self.projection = GProjection(
            mesh_pos=mesh_pos
        )

        # VGG features (960) + vertex coordinates (3)
        input_dim = self.encoder.features_dim + 3

        # Next stages also receive hidden features
        stage_input_dim = input_dim + hidden_dim

        adjacency = topology["adjacency_levels"]

        # 3. Graph networks for the three mesh resolutions
        self.gcns = nn.ModuleList([
            # Stage 1: 963 -> 192 -> 3
            GBottleneck(
                num_blocks,
                input_dim,
                hidden_dim,
                3,
                adjacency[0],
                activation=gconv_activation,
            ),

            # Stage 2: 1155 -> 192 -> 3
            GBottleneck(
                num_blocks,
                stage_input_dim,
                hidden_dim,
                3,
                adjacency[1],
                activation=gconv_activation,
            ),

            # Stage 3: 1155 -> 192 -> 192
            GBottleneck(
                num_blocks,
                stage_input_dim,
                hidden_dim,
                hidden_dim,
                adjacency[2],
                activation=gconv_activation,
            ),
        ])

        # 4. Mesh feature upsampling
        self.unpooling = nn.ModuleList([
            GUnpooling(
                topology["unpool_edges"][0],
                in_num=156,
            ),
            GUnpooling(
                topology["unpool_edges"][1],
                in_num=618,
            ),
        ])

        # 5. Final coordinate prediction layer
        self.final_gconv = GConv(
            hidden_dim,
            3,
            adjacency[2],
        )

        self.gconv_activation = gconv_activation

        # Initial ellipsoid coordinates, shifted into mesh space
        initial_vertices = torch.as_tensor(
            topology["initial_vertices"],
            dtype=torch.float32,
        )

        mesh_offset = torch.tensor(
            mesh_pos,
            dtype=torch.float32,
        )

        if initial_vertices.shape != (156, 3):
            raise ValueError(
                "Expected initial ellipsoid vertices with shape (156, 3)"
            )

        self.register_buffer(
            "init_vertices",
            initial_vertices - mesh_offset,
        )

    def forward(self, img):
        """
        Args:
            img: (B, 3, 224, 224)

        Returns:
            pred_coord:
                Predicted meshes at all three resolutions.
        """

        if img.ndim != 4 or img.shape[1] != 3:
            raise ValueError(
                "Expected image input with shape (B, 3, H, W)"
            )

        if img.shape[-2:] != (224, 224):
            raise ValueError(
                "Pixel2Mesh encoder currently expects 224x224 images"
            )

        batch_size = img.shape[0]
        resolution = img.shape[-2:]

        # --------------------------------------------------
        # Image encoding
        # --------------------------------------------------

        img_feats = self.encoder(img)

        # --------------------------------------------------
        # Stage 1: 156 vertices
        # --------------------------------------------------

        init_pts = self.init_vertices.unsqueeze(0).expand(
            batch_size, -1, -1
        )

        x = self.projection(
            resolution,
            img_feats,
            init_pts,
        )

        x1, x_hidden = self.gcns[0](x)

        # Prepare coordinates for stage 2
        x1_up = self.unpooling[0](x1)

        # --------------------------------------------------
        # Stage 2: 618 vertices
        # --------------------------------------------------

        x = self.projection(
            resolution,
            img_feats,
            x1,
        )

        x = torch.cat(
            [x, x_hidden],
            dim=2,
        )

        x = self.unpooling[0](x)

        x2, x_hidden = self.gcns[1](x)

        # Prepare coordinates for stage 3
        x2_up = self.unpooling[1](x2)

        # --------------------------------------------------
        # Stage 3: 2466 vertices
        # --------------------------------------------------

        x = self.projection(
            resolution,
            img_feats,
            x2,
        )

        x = torch.cat(
            [x, x_hidden],
            dim=2,
        )

        x = self.unpooling[1](x)

        x3, _ = self.gcns[2](x)

        if self.gconv_activation:
            x3 = F.relu(x3)

        x3 = self.final_gconv(x3)

        # --------------------------------------------------
        # Return all three predicted meshes
        # --------------------------------------------------

        return {
            "pred_coord": [x1, x2, x3],

            "pred_coord_before_deform": [
                init_pts,
                x1_up,
                x2_up,
            ],
        }
