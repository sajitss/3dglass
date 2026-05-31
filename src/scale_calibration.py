import open3d as o3d
import trimesh
import numpy as np
import yaml
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional
from .utils import print_info, print_success, print_warning, print_error

class ScaleCalibration:
    """
    Handles metric scaling and physical calibration of reconstructed 3D models.
    Supports interactive GUI point picking using Open3D and automatic scale computation.
    Exports scaled outputs to STL, PLY, and OBJ formats.
    """
    def __init__(self, config: Dict[str, Any], project_dirs: Dict[str, Path]):
        self.config = config
        self.dirs = project_dirs
        self.scale_config_path = self.dirs["reports"] / "scale_config.yaml"
        
    def pick_points_visually(self, ply_path: Path) -> List[int]:
        """
        Launches an Open3D visualization window allowing the user to select 
        exactly two 3D coordinates on the model via Shift + LeftClick.
        """
        print_info(f"Opening interactive 3D point picker on: {ply_path.name}")
        print_info("INSTRUCTIONS:")
        print_info("  1. Press and hold 'Shift' and 'Left-Click' to pick a point.")
        print_info("  2. Select exactly two points (e.g., top and bottom rim of the tumbler).")
        print_info("  3. Press 'Q' or close the window to submit your selection.")
        
        pcd = o3d.io.read_point_cloud(str(ply_path))
        if not pcd.has_points():
            # Try reading as mesh if it's a mesh PLY
            mesh = o3d.io.read_triangle_mesh(str(ply_path))
            pcd = o3d.geometry.PointCloud()
            pcd.points = mesh.vertices
            
        if not pcd.has_points():
            err_msg = f"Failed to load point cloud points from: {ply_path}"
            print_error(err_msg)
            raise ValueError(err_msg)
            
        vis = o3d.visualization.VisualizerWithEditing()
        vis.create_window(window_name="3D Scan Point Picker (Shift+LeftClick to select)", width=1280, height=720)
        vis.add_geometry(pcd)
        vis.run()
        vis.destroy_window()
        
        picked = vis.get_picked_points()
        print_info(f"Selected point indices: {picked}")
        return picked

    def calculate_scale_factor(
        self,
        ply_path: Path,
        real_distance: float,
        picked_indices: Optional[List[int]] = None,
        manual_coords: Optional[Tuple[np.ndarray, np.ndarray]] = None
    ) -> float:
        """
        Calculates the uniform scale factor.
        Either picked_indices or manual_coords must be provided.
        """
        pcd = o3d.io.read_point_cloud(str(ply_path))
        if not pcd.has_points():
            mesh = o3d.io.read_triangle_mesh(str(ply_path))
            pcd = o3d.geometry.PointCloud()
            pcd.points = mesh.vertices
            
        points = np.asarray(pcd.points)
        
        p1, p2 = None, None
        
        if picked_indices is not None and len(picked_indices) >= 2:
            idx1, idx2 = picked_indices[0], picked_indices[1]
            p1 = points[idx1]
            p2 = points[idx2]
            print_info(f"Point 1 (Picked Index {idx1}): {p1}")
            print_info(f"Point 2 (Picked Index {idx2}): {p2}")
        elif manual_coords is not None:
            p1, p2 = manual_coords[0], manual_coords[1]
            print_info(f"Point 1 (Manual): {p1}")
            print_info(f"Point 2 (Manual): {p2}")
        else:
            err_msg = "Must provide either selected point indices or manual 3D coordinates to calibrate scale."
            print_error(err_msg)
            raise ValueError(err_msg)
            
        # Compute arbitrary Euclidean distance
        arbitrary_distance = float(np.linalg.norm(p1 - p2))
        if arbitrary_distance == 0:
            raise ValueError("Distance between picked points is zero. Please select two distinct features.")
            
        scale_factor = real_distance / arbitrary_distance
        
        print_success(f"Arbitrary Model Distance: {arbitrary_distance:.6f} units")
        print_success(f"Target Real Distance: {real_distance:.2f} mm")
        print_success(f"Computed scale factor: {scale_factor:.6e}")
        
        # Save scale config
        scale_info = {
            "real_distance_mm": real_distance,
            "arbitrary_distance": arbitrary_distance,
            "scale_factor": scale_factor,
            "p1": p1.tolist(),
            "p2": p2.tolist()
        }
        with open(self.scale_config_path, "w") as f:
            yaml.dump(scale_info, f, default_flow_style=False)
            
        return scale_factor

    def apply_scaling(self, scale_factor: float):
        """
        Applies scaling to point clouds and meshes, and exports scaled models to PLY, OBJ, STL.
        """
        output_dir = self.dirs["output"]
        
        # 1. Scale point cloud (fused.ply or dense_cloud.ply)
        dense_ply = output_dir / "dense_cloud.ply"
        if not dense_ply.exists():
            dense_ply = output_dir / "fused.ply"
            
        if dense_ply.exists():
            print_info(f"Scaling dense point cloud: {dense_ply.name}...")
            pcd = o3d.io.read_point_cloud(str(dense_ply))
            # Translate/center or just scale around origin
            pcd.scale(scale_factor, center=np.array([0, 0, 0]))
            
            scaled_pcd_path = output_dir / "dense_cloud_scaled.ply"
            o3d.io.write_point_cloud(str(scaled_pcd_path), pcd)
            print_success(f"Exported scaled point cloud: {scaled_pcd_path}")
            
        # 2. Scale textured OBJ mesh
        textured_obj = output_dir / "tumbler_textured.obj"
        if textured_obj.exists():
            print_info(f"Scaling textured mesh: {textured_obj.name}...")
            # Load mesh using trimesh (keeps textures/material intact)
            mesh = trimesh.load(str(textured_obj))
            
            # Apply scale factor
            mesh.apply_scale(scale_factor)
            
            # Export scaled OBJ (this references the same texture/material)
            scaled_obj_path = output_dir / "tumbler_textured_scaled.obj"
            mesh.export(str(scaled_obj_path))
            print_success(f"Exported scaled textured OBJ: {scaled_obj_path}")
            
            # Export scaled STL (Standard Tessellation Language - used in CAD/3D printing)
            scaled_stl_path = output_dir / "tumbler_mesh_scaled.stl"
            mesh.export(str(scaled_stl_path))
            print_success(f"Exported scaled STL mesh (for 3D Printing / CAD): {scaled_stl_path}")
            
            # Export scaled PLY mesh
            scaled_mesh_ply_path = output_dir / "tumbler_mesh_scaled.ply"
            mesh.export(str(scaled_mesh_ply_path))
            print_success(f"Exported scaled PLY mesh: {scaled_mesh_ply_path}")
        else:
            # Scale untextured mesh PLY if textured OBJ is missing
            untextured_mesh = output_dir / "reconstructed_mesh.ply"
            if untextured_mesh.exists():
                print_info(f"Scaling untextured mesh: {untextured_mesh.name}...")
                mesh = trimesh.load(str(untextured_mesh))
                mesh.apply_scale(scale_factor)
                
                scaled_mesh_ply_path = output_dir / "tumbler_mesh_scaled.ply"
                mesh.export(str(scaled_mesh_ply_path))
                
                scaled_stl_path = output_dir / "tumbler_mesh_scaled.stl"
                mesh.export(str(scaled_stl_path))
                print_success(f"Exported scaled PLY and STL meshes.")
                
        print_success("Scale calibration process completed successfully!")
