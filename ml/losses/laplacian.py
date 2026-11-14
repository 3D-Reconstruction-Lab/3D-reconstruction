
import torch
import torch.nn.functional as F


def laplace_coordinates(vertices, laplace_indices):
    """
    Calculate Laplacian coordinates for every mesh vertex.

    Args:
        vertices: (B, N, 3)
        laplace_indices: (N, 10)
            First 8 columns: neighbor indices
            Second-last column: self index
            Last column: neighbor count

    Returns:
        Laplacian coordinates: (B, N, 3)
    """

    if vertices.ndim != 3 or vertices.shape[-1] != 3:
        raise ValueError("vertices must have shape (B, N, 3)")

    laplace_indices = torch.as_tensor(
        laplace_indices,
        dtype=torch.long,
        device=vertices.device
    )

    batch_size, num_vertices, _ = vertices.shape

    if laplace_indices.shape != (num_vertices, 10):
        raise ValueError(
            f"Expected Laplacian indices ({num_vertices}, 10), "
            f"got {tuple(laplace_indices.shape)}"
        )

    # Extract the 8 neighbor indices
    indices = laplace_indices[:, :-2]

    # Mark invalid padded indices
    invalid_mask = indices < 0

    # Replace invalid indices temporarily with zero
    safe_indices = indices.masked_fill(invalid_mask, 0)

    if safe_indices.max() >= num_vertices:
        raise ValueError("Invalid neighbor index")

    # Gather neighboring vertex coordinates
    neighbors = vertices[:, safe_indices, :]

    # Ignore padded neighbors
    neighbors = neighbors.masked_fill(
        invalid_mask[None, :, :, None],
        0.0
    )

    # Calculate mean neighbor position
    neighbor_sum = neighbors.sum(dim=2)

    neighbor_count = laplace_indices[:, -1].to(
        dtype=vertices.dtype
    )

    if torch.any(neighbor_count <= 0):
        raise ValueError("Every vertex must have at least one neighbor")

    neighbor_mean = (
        neighbor_sum / neighbor_count[None, :, None]
    )

    # Laplacian coordinate = vertex - mean of neighbors
    return vertices - neighbor_mean


def laplacian_regularization_loss(
    before,
    after,
    laplace_indices,
    block_idx
):
    """
    Compare mesh Laplacian coordinates before and after deformation.

    Also calculates the movement loss for stages 2 and 3.
    """

    if before.shape != after.shape:
        raise ValueError("Before and after shapes must match")

    if block_idx not in (0, 1, 2):
        raise ValueError("block_idx must be 0, 1, or 2")

    lap_before = laplace_coordinates(
        before,
        laplace_indices
    )

    lap_after = laplace_coordinates(
        after,
        laplace_indices
    )

    # Preserve local mesh geometry
    laplace_loss = (
        F.mse_loss(lap_before, lap_after) * 3
    )

    # Penalize absolute movement in stages 2 and 3
    if block_idx > 0:
        move_loss = F.mse_loss(before, after) * 3
    else:
        move_loss = before.new_zeros(())

    return laplace_loss, move_loss
