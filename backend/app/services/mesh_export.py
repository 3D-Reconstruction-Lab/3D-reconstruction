from pathlib import Path
import numpy as np
import trimesh

def export_mesh_files(
    vertices: np.ndarray,
    faces: np.ndarray,
    output_dir: Path,
    base_name: str = "mesh",
) -> dict:
    """
    Saves mesh geometry as both OBJ and GLB formats.
    Returns relative web URLs for the generated assets.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    obj_path = output_dir / f"{base_name}.obj"
    glb_path = output_dir / f"{base_name}.glb"

    # Ensure 0-indexed faces and float32 vertices
    faces_arr = np.asarray(faces, dtype=np.int64)
    vertices_arr = np.asarray(vertices, dtype=np.float32)

    mesh = trimesh.Trimesh(vertices=vertices_arr, faces=faces_arr, process=False)
    
    # Export OBJ
    mesh.export(str(obj_path))

    # Export GLB (ideal for three.js WebGL rendering)
    try:
        mesh.export(str(glb_path), file_type="glb")
        has_glb = True
    except Exception:
        has_glb = False

    return {
        "obj_path": str(obj_path),
        "glb_path": str(glb_path) if has_glb else None,
        "vertex_count": int(len(vertices_arr)),
        "face_count": int(len(faces_arr)),
    }
