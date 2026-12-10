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

    # Fix face winding so all triangles have consistent outward orientation
    trimesh.repair.fix_winding(mesh)
    center = mesh.vertices.mean(axis=0)
    outward_frac = ((mesh.face_normals * (mesh.triangles_center - center)).sum(axis=1) > 0).mean()
    if outward_frac < 0.5:
        mesh.faces = mesh.faces[:, ::-1]

    # Apply light Taubin smoothing to remove high-frequency striping/ridging without shrinking
    trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=-0.53, iterations=3)

    # Recompute smooth vertex normals before export
    mesh.fix_normals()
    _ = mesh.vertex_normals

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
