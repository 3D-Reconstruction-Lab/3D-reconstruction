
import torch
import torch.nn as nn

from ml.losses.chamfer import chamfer_distance_loss
from ml.losses.mesh_regularization import edge_regularization_loss
from ml.losses.normal_consistency import normal_consistency_loss
from ml.losses.laplacian import laplacian_regularization_loss


class P2MLoss(nn.Module):
    """
    Combined reconstruction objective for Pixel2Mesh.

    Combines:
        1. Chamfer distance
        2. Normal consistency
        3. Edge regularization
        4. Laplacian regularization
        5. Movement regularization
    """

    def __init__(
        self,
        topology,
        chamfer_opposite=1.0,
        normal_weight=1.6e-4,
        edge_weight=0.3,
        laplace_weight=0.5,
        move_weight=0.1,
    ):
        super().__init__()

        self.chamfer_opposite = chamfer_opposite
        self.normal_weight = normal_weight
        self.edge_weight = edge_weight
        self.laplace_weight = laplace_weight
        self.move_weight = move_weight

        # Stage-specific Laplacian weighting
        self.laplace_constants = (0.2, 1.0, 1.0)

        # Store actual Pixel2Mesh topology as buffers
        for i in range(3):
            self.register_buffer(
                f"edges_{i}",
                torch.as_tensor(
                    topology["edge_levels"][i],
                    dtype=torch.long
                )
            )

            self.register_buffer(
                f"laplace_indices_{i}",
                torch.as_tensor(
                    topology["neighbor_metadata"][i],
                    dtype=torch.long
                )
            )

    def forward(self, model_output, gt_points, gt_normals):

        predictions = model_output["pred_coord"]
        before_deform = model_output["pred_coord_before_deform"]

        if len(predictions) != 3 or len(before_deform) != 3:
            raise ValueError("Expected exactly three mesh stages")

        device = predictions[0].device
        dtype = predictions[0].dtype

        gt_points = gt_points.to(device=device, dtype=dtype)
        gt_normals = gt_normals.to(device=device, dtype=dtype)

        chamfer_losses = []
        normal_losses = []
        edge_losses = []
        laplace_losses = []
        movement_losses = []

        for i in range(3):

            pred = predictions[i]
            before = before_deform[i]

            edges = getattr(self, f"edges_{i}")
            laplace_indices = getattr(
                self, f"laplace_indices_{i}"
            )

            # 1. Chamfer distance
            chamfer, nearest_indices = chamfer_distance_loss(
                pred,
                gt_points,
                opposite_weight=self.chamfer_opposite
            )

            # 2. Normal consistency
            normal = normal_consistency_loss(
                pred,
                gt_normals,
                nearest_indices,
                edges
            )

            # 3. Edge regularization
            edge = edge_regularization_loss(
                pred,
                edges
            )

            # 4. Laplacian and movement regularization
            laplace, movement = laplacian_regularization_loss(
                before,
                pred,
                laplace_indices,
                block_idx=i
            )

            chamfer_losses.append(chamfer)
            normal_losses.append(normal)
            edge_losses.append(edge)
            laplace_losses.append(laplace)
            movement_losses.append(movement)

        # Aggregate losses over all three stages
        chamfer_total = torch.stack(chamfer_losses).sum()
        normal_total = torch.stack(normal_losses).sum()
        edge_total = torch.stack(edge_losses).sum()

        laplace_total = sum(
            self.laplace_constants[i] * laplace_losses[i]
            for i in range(3)
        )

        movement_total = sum(
            self.laplace_constants[i] * movement_losses[i]
            for i in range(3)
        )

        # Combined reconstruction objective
        total_loss = (
            chamfer_total
            + self.normal_weight * normal_total
            + self.edge_weight * edge_total
            + self.laplace_weight * laplace_total
            + self.move_weight * movement_total
        )

        return {
            "total": total_loss,
            "chamfer": chamfer_total,
            "normal": normal_total,
            "edge": edge_total,
            "laplacian": laplace_total,
            "movement": movement_total,
        }
