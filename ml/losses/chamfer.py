
import torch


def chamfer_distance_loss(
    pred_vertices,
    gt_points,
    opposite_weight=1.0
):
    """
    Calculates bidirectional Chamfer Distance.

    Args:
        pred_vertices: (B, N, 3) predicted mesh vertices
        gt_points: (B, M, 3) ground-truth point cloud
        opposite_weight: weight for predicted-to-ground-truth distance

    Returns:
        loss: scalar Chamfer loss
        nearest_gt_indices: (B, N), nearest GT point for each predicted vertex
    """

    if pred_vertices.ndim != 3 or pred_vertices.shape[-1] != 3:
        raise ValueError("pred_vertices must have shape (B, N, 3)")

    if gt_points.ndim != 3 or gt_points.shape[-1] != 3:
        raise ValueError("gt_points must have shape (B, M, 3)")

    if pred_vertices.shape[0] != gt_points.shape[0]:
        raise ValueError("Batch sizes must match")

    if pred_vertices.device != gt_points.device:
        raise ValueError("Both point sets must be on the same device")

    if pred_vertices.shape[1] == 0 or gt_points.shape[1] == 0:
        raise ValueError("Point sets cannot be empty")

    # Pairwise squared Euclidean distances
    # distances = torch.cdist(
    #     pred_vertices,
    #     gt_points,
    #     p=2
    # ).square()
    distances = torch.cdist(
        pred_vertices,
        gt_points,
        p=2,
        compute_mode="donot_use_mm_for_euclid_dist"
    ).square()

    # Each predicted vertex finds its nearest GT point
    pred_to_gt, nearest_gt_indices = distances.min(dim=2)

    # Each GT point finds its nearest predicted vertex
    gt_to_pred = distances.min(dim=1).values

    # Bidirectional Chamfer loss
    loss = (
        gt_to_pred.mean()
        + opposite_weight * pred_to_gt.mean()
    )

    return loss, nearest_gt_indices
