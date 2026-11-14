
import pickle
from pathlib import Path

import numpy as np
import torch


class RestrictedUnpickler(pickle.Unpickler):
    """Safely load the NumPy structures stored in info_ellipsoid.dat."""

    ALLOWED_GLOBALS = {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(
                f"Blocked pickle global: {module}.{name}"
            )

        return super().find_class(module, name)


def load_metadata(path: Path):
    """Load the original Pixel2Mesh ellipsoid metadata."""

    with path.open("rb") as file:
        return RestrictedUnpickler(
            file, encoding="bytes"
        ).load()


def load_obj_faces(path: Path) -> np.ndarray:
    """Read triangular face indices from an OBJ file."""

    faces = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.startswith("f "):
                indices = [
                    int(part.split("/")[0]) - 1
                    for part in line.strip().split()[1:]
                ]

                if len(indices) != 3:
                    raise ValueError(
                        f"Expected triangular faces in {path}"
                    )

                faces.append(indices)

    return np.asarray(faces, dtype=np.int64)

def convert_to_sparse_tensor(adjacency_data):
    """Convert (indices, values, shape) into a PyTorch sparse COO tensor."""

    indices, values, shape = adjacency_data

    indices = torch.as_tensor(
        np.asarray(indices, dtype=np.int64).T,
        dtype=torch.long
    )

    values = torch.as_tensor(
        np.asarray(values, dtype=np.float32),
        dtype=torch.float32
    )

    return torch.sparse_coo_tensor(
        indices,
        values,
        size=tuple(shape)
    ).coalesce()

def load_ellipsoid_topology(data_dir):
    """
    Load all three ellipsoid mesh resolutions and unpooling edges.

    Returns a dictionary containing:
        stages: vertex coordinates and face connectivity
        unpool_edges: edges used to generate new vertices
        metadata: original auxiliary metadata
    """

    data_dir = Path(data_dir)

    metadata = load_metadata(
        data_dir / "info_ellipsoid.dat"
    )

    if not isinstance(metadata, tuple) or len(metadata) != 8:
        raise ValueError("Unexpected ellipsoid metadata format.")

    vertex_levels = metadata[6]
    adjacency_levels = [
        convert_to_sparse_tensor(level[1])
        for level in metadata[1:4]
    ]    
    edge_levels = [
        np.asarray(level[1][0], dtype=np.int64)
        for level in metadata[1:4]
    ]
    unpool_levels = metadata[4]

    expected_vertices = [156, 618, 2466]
    expected_faces = [308, 1232, 4928]

    stages = []

    for level in range(3):
        vertices = np.asarray(
            vertex_levels[level], dtype=np.float32
        )

        faces = load_obj_faces(
            data_dir / f"face{level + 1}.obj"
        )

        if vertices.shape != (expected_vertices[level], 3):
            raise ValueError(
                f"Level {level + 1}: incorrect vertex shape "
                f"{vertices.shape}"
            )

        if faces.shape != (expected_faces[level], 3):
            raise ValueError(
                f"Level {level + 1}: incorrect face shape "
                f"{faces.shape}"
            )

        if faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError(
                f"Level {level + 1}: invalid face indices."
            )

        stages.append({
            "vertices": vertices,
            "faces": faces,
        })

    unpool_edges = [
        np.asarray(edges, dtype=np.int64)
        for edges in unpool_levels
    ]

    for level, edges in enumerate(unpool_edges):
        if edges.shape != (expected_faces[level] * 3 // 2, 2):
            raise ValueError(
                f"Unpool level {level + 1}: unexpected shape "
                f"{edges.shape}"
            )

        if edges.min() < 0 or edges.max() >= expected_vertices[level]:
            raise ValueError(
                f"Unpool level {level + 1}: invalid edge indices."
            )

    return {
        "stages": stages,
        "unpool_edges": unpool_edges,
        "auxiliary_metadata": metadata[1:4],
        "connectivity_records": metadata[5],
        "neighbor_metadata": metadata[7],
        "adjacency_levels": adjacency_levels,
        "initial_vertices": np.asarray(
            metadata[0], dtype=np.float32
        ),
        "edge_levels": edge_levels,
    }

if __name__ == "__main__":
    data_dir = Path(__file__).parent / "data" / "ellipsoid"

    topology = load_ellipsoid_topology(data_dir)

    print("Adjacency matrices:")
    for i, adj in enumerate(topology["adjacency_levels"]):
        print(
            f"Level {i + 1}: shape={adj.shape}, "
            f"non-zero entries={adj._nnz()}"
        )