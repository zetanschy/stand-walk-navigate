from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh
import isaaclab.sim as sim_utils
import warp as wp
from pxr import UsdGeom
import omni.log
from isaaclab.terrains.trimesh.utils import make_plane
import torch
import numpy as np

def _initiate_meshes(mesh_prim_paths, device): 
    meshes: dict[str, wp.Mesh] = {}
    # check number of mesh prims provided
    if len(mesh_prim_paths) != 1:
        raise NotImplementedError(
            f"RayCaster currently only supports one mesh prim. Received: {len(mesh_prim_paths)}"
        )

    # read prims to ray-cast
    for mesh_prim_path in mesh_prim_paths:
        # check if the prim is a plane - handle PhysX plane as a special case
        # if a plane exists then we need to create an infinite mesh that is a plane
        mesh_prim = sim_utils.get_first_matching_child_prim(
            mesh_prim_path, lambda prim: prim.GetTypeName() == "Plane"
        )
        # if we did not find a plane then we need to read the mesh
        if mesh_prim is None:
            # obtain the mesh prim
            mesh_prim = sim_utils.get_first_matching_child_prim(
                mesh_prim_path, lambda prim: prim.GetTypeName() == "Mesh"
            )
            # check if valid
            if mesh_prim is None or not mesh_prim.IsValid():
                raise RuntimeError(f"Invalid mesh prim path: {mesh_prim_path}")
            # cast into UsdGeomMesh
            mesh_prim = UsdGeom.Mesh(mesh_prim)
            # read the vertices and faces
            points = np.asarray(mesh_prim.GetPointsAttr().Get())
            indices = np.asarray(mesh_prim.GetFaceVertexIndicesAttr().Get())
            wp_mesh = convert_to_warp_mesh(points, indices, device=device)
            # print info
            omni.log.info(
                f"Read mesh prim: {mesh_prim.GetPath()} with {len(points)} vertices and {len(indices)} faces."
            )
        else:
            mesh = make_plane(size=(2e6, 2e6), height=0.0, center_zero=True)
            wp_mesh = convert_to_warp_mesh(mesh.vertices, mesh.faces, device=device)
            # print info
            omni.log.info(f"Created infinite plane mesh prim: {mesh_prim.GetPath()}.")
        # add the warp mesh to the list
        meshes[mesh_prim_path] = wp_mesh

    # throw an error if no meshes are found
    if all([mesh_prim_path not in meshes for mesh_prim_path in mesh_prim_paths]):
        raise RuntimeError(
            f"No meshes found for ray-casting! Please check the mesh prim paths: {mesh_prim_paths}"
        )

    return meshes

def get_height_at_pos(scan_pos_w, env_ids, des_pos_w, device="cpu"):
    """ Get the height at the desired positions (des_pos_w in (len(env_ids),num_points,2)) in the world frame. The position is computed relative to the scan_pos_w (len(env_ids),3). """
    
    ray_starts_w = torch.zeros((len(env_ids), des_pos_w.size(1), 3), device=device)
    ray_starts_w += scan_pos_w[:,None,:] # The scans should be relative to the scan_pos_w (for example this can be the env_origins)
    ray_starts_w[:,:,:2] += des_pos_w[:,:,:2] # Add the desired positions in world frame (relative to the env_origin)
    ray_starts_w[:, :, 2] += 20. # offset

    ray_directions_w = torch.zeros_like(ray_starts_w)
    ray_directions_w[:,:,2] = -1.0
    # Get the meshes (can be done once outside this function)
    mesh_prim_paths = ["/World/ground/terrain/mesh"]
    meshes = _initiate_meshes(mesh_prim_paths, device)


    # ray cast and store the hits
    ray_hits_w = raycast_mesh(
        ray_starts_w,
        ray_directions_w,
        max_dist=1e6,
        mesh=meshes[mesh_prim_paths[0]],
    )[0]

    return ray_hits_w

