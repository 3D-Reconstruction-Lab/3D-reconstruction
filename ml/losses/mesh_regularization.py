
import torch
import torch.nn.functional as F


def edge_regularization_loss(pred_vertices, edges):
    """
    Penalizes large distances between connected mesh vertices.

    Args:
        pred_vertices: (B, N, 3)
        edges: (E, 2)

    Returns:
        Scalar edge regularization loss.
    """

    if pred_vertices.ndim != 3 or pred_vertices.shape[-1] != 3:
        raise ValueError(
            "pred_vertices must have shape (B, N, 3)"
        )

    edges = torch.as_tensor(
        edges,
        dtype=torch.long,
        device=pred_vertices.device
    )

    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("edges must have shape (E, 2)")

    if edges.numel() == 0:
        raise ValueError("edges cannot be empty")

    if edges.min() < 0 or edges.max() >= pred_vertices.shape[1]:
        raise ValueError("Edge index is outside the vertex range")

    vertex_a = pred_vertices[:, edges[:, 0], :]
    vertex_b = pred_vertices[:, edges[:, 1], :]

    loss = F.mse_loss(vertex_a, vertex_b)

    return loss * pred_vertices.shape[-1]
