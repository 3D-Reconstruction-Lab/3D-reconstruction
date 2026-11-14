
import torch
import torch.nn.functional as F


def normal_consistency_loss(
    pred_vertices,
    gt_normals,
    nearest_gt_indices,
    edges
):
    """
    Measures alignment between predicted mesh edges
    and corresponding ground-truth surface normals.
    """

    if pred_vertices.ndim != 3 or pred_vertices.shape[-1] != 3:
        raise ValueError("pred_vertices must have shape (B, N, 3)")

    if gt_normals.ndim != 3 or gt_normals.shape[-1] != 3:
        raise ValueError("gt_normals must have shape (B, M, 3)")

    batch_size, num_vertices, _ = pred_vertices.shape

    if gt_normals.shape[0] != batch_size:
        raise ValueError("Batch sizes must match")

    if nearest_gt_indices.shape != (batch_size, num_vertices):
        raise ValueError("nearest_gt_indices must have shape (B, N)")

    edges = torch.as_tensor(
        edges,
        dtype=torch.long,
        device=pred_vertices.device
    )

    nearest_gt_indices = nearest_gt_indices.to(
        device=pred_vertices.device,
        dtype=torch.long
    )

    # Find the nearest GT normal for every predicted vertex
    batch_indices = torch.arange(
        batch_size,
        device=pred_vertices.device
    ).unsqueeze(1)

    nearest_normals = gt_normals[
        batch_indices,
        nearest_gt_indices
    ]

    # Calculate predicted mesh edge directions
    edge_vectors = (
        pred_vertices[:, edges[:, 0], :]
        - pred_vertices[:, edges[:, 1], :]
    )

    edge_vectors = F.normalize(edge_vectors, dim=-1)

    # Get the corresponding GT normal at each edge's first endpoint
    normals = nearest_normals[:, edges[:, 0], :]
    normals = F.normalize(normals, dim=-1)

    # Penalize alignment between edge directions and surface normals
    cosine = torch.abs(
        torch.sum(edge_vectors * normals, dim=-1)
    )

    return cosine.mean()
