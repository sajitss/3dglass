import os
import shutil
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from .utils import print_info, print_success, print_warning, print_error, run_command

class OpenMvsRunner:
    """
    Orchestrates the OpenMVS pipeline to generate dense point clouds,
    meshes, mesh refinements, and textured 3D models.
    Supports resumption of intermediate steps.
    """
    def __init__(self, config: Dict[str, Any], project_dirs: Dict[str, Path]):
        self.config = config
        self.dirs = project_dirs
        
        # Load binary names from config paths
        paths_config = config.get("paths", {})
        self.interface_colmap_cmd = paths_config.get("interface_colmap", "InterfaceCOLMAP")
        self.densify_cmd = paths_config.get("densify_point_cloud", "DensifyPointCloud")
        self.reconstruct_cmd = paths_config.get("reconstruct_mesh", "ReconstructMesh")
        self.refine_cmd = paths_config.get("refine_mesh", "RefineMesh")
        self.texture_cmd = paths_config.get("texture_mesh", "TextureMesh")
        
        # Load parameters
        mvs_config = config.get("openmvs", {})
        self.resolution_level = mvs_config.get("resolution_level", 1)
        self.min_point_distance = mvs_config.get("min_point_distance", 2.0)
        self.refine_iterations = mvs_config.get("refine_iterations", 3)
        self.texture_resolution = mvs_config.get("texture_resolution", 4096)
        
        # Define project intermediate files
        self.openmvs_dir = self.dirs["openmvs"]
        self.scene_mvs = self.openmvs_dir / "scene.mvs"
        self.scene_dense_mvs = self.openmvs_dir / "scene_dense.mvs"
        self.scene_mesh_mvs = self.openmvs_dir / "scene_mesh.mvs"
        self.scene_mesh_refined_mvs = self.openmvs_dir / "scene_mesh_refined.mvs"
        
        # Final output textured mesh paths
        self.output_dir = self.dirs["output"]
        self.textured_mvs = self.output_dir / "tumbler_textured.mvs"
        self.textured_obj = self.output_dir / "tumbler_textured.obj"
        
    def run_interface_colmap(self, force: bool = False):
        """
        Converts COLMAP undistorted workspace to OpenMVS scene.
        """
        if self.scene_mvs.exists():
            if not force:
                print_info("OpenMVS scene already exists. Skipping InterfaceCOLMAP.")
                return
            else:
                print_info("Deleting stale OpenMVS scene...")
                try:
                    self.scene_mvs.unlink()
                except Exception as e:
                    print_warning(f"Could not delete {self.scene_mvs.name}: {e}")
            
        print_info("Stage 7.1: Exporting COLMAP to OpenMVS Format...")
        dense_dir = self.dirs["colmap_dense"]
        sparse_dir = dense_dir / "sparse"
        
        # OpenMVS InterfaceCOLMAP historically requires COLMAP sparse files in TEXT format (.txt),
        # but COLMAP's undistorter produces them in BINARY format (.bin).
        # We dynamically convert them to TXT if not already done, and hide the BIN files during translation.
        bin_files = list(sparse_dir.glob("*.bin"))
        txt_files = list(sparse_dir.glob("*.txt"))
        
        if bin_files and not txt_files:
            print_info("COLMAP sparse files found in binary format. Converting to text format for OpenMVS compatibility...")
            colmap_cmd = self.config.get("paths", {}).get("colmap", "colmap")
            convert_cmd = [
                colmap_cmd, "model_converter",
                "--input_path", str(sparse_dir),
                "--output_path", str(sparse_dir),
                "--output_type", "TXT"
            ]
            convert_log = self.dirs["logs"] / "colmap_model_converter_openmvs.log"
            try:
                run_command(convert_cmd, log_file=convert_log)
                print_success("Successfully converted COLMAP model to text format.")
            except Exception as e:
                print_warning(f"COLMAP model_converter failed: {e}. Attempting translation directly.")
        
        # Hide the .bin files so InterfaceCOLMAP is forced to read the .txt files
        renamed_bins = []
        for bin_file in sparse_dir.glob("*.bin"):
            try:
                bak_path = bin_file.with_suffix(".bin.bak")
                bin_file.rename(bak_path)
                renamed_bins.append((bak_path, bin_file))
            except Exception as rename_err:
                print_warning(f"Could not temporarily rename {bin_file.name}: {rename_err}")
                
        try:
            cmd = [
                self.interface_colmap_cmd,
                "-i", str(dense_dir),
                "-o", str(self.scene_mvs)
            ]
            
            log_file = self.dirs["logs"] / "openmvs_interface_colmap.log"
            run_command(cmd, cwd=self.openmvs_dir, log_file=log_file)
            
            if not self.scene_mvs.exists():
                err_msg = f"InterfaceCOLMAP completed but did not produce: {self.scene_mvs}"
                print_error(err_msg)
                raise FileNotFoundError(err_msg)
                
            print_success(f"COLMAP data converted to OpenMVS scene: {self.scene_mvs}")
        finally:
            # Always restore the original .bin files back to their original names
            for bak_path, original_path in renamed_bins:
                try:
                    if bak_path.exists():
                        bak_path.rename(original_path)
                except Exception as restore_err:
                    print_warning(f"Failed to restore {bak_path.name}: {restore_err}")

    def run_densify_point_cloud(self, force: bool = False):
        """
        Generates ultra-dense point cloud from OpenMVS scene.
        """
        if self.scene_dense_mvs.exists():
            if not force:
                print_info("Dense point cloud already densified. Skipping DensifyPointCloud.")
                return
            else:
                print_info("Deleting stale densified point cloud...")
                try:
                    self.scene_dense_mvs.unlink()
                except Exception as e:
                    print_warning(f"Could not delete {self.scene_dense_mvs.name}: {e}")
            
        print_info("Stage 7.2: Running OpenMVS DensifyPointCloud...")
        
        cmd = [
            self.densify_cmd,
            "-i", str(self.scene_mvs),
            "-o", str(self.scene_dense_mvs),
            "--resolution-level", str(self.resolution_level)
        ]
        
        log_file = self.dirs["logs"] / "openmvs_densify_point_cloud.log"
        run_command(cmd, cwd=self.openmvs_dir, log_file=log_file)
        
        if not self.scene_dense_mvs.exists():
            err_msg = f"DensifyPointCloud failed to generate: {self.scene_dense_mvs}"
            print_error(err_msg)
            raise FileNotFoundError(err_msg)
            
        # Copy the dense point cloud PLY if generated
        dense_ply = self.openmvs_dir / "scene_dense.ply"
        if dense_ply.exists():
            shutil.copy2(dense_ply, self.output_dir / "dense_cloud.ply")
            print_success(f"Exported dense point cloud to output folder: {self.output_dir / 'dense_cloud.ply'}")
            
        print_success(f"OpenMVS point cloud densification complete: {self.scene_dense_mvs}")

    def run_reconstruct_mesh(self, force: bool = False):
        """
        Reconstructs the initial surface mesh.
        """
        # Count images in selected frames directory to avoid crashes on extremely sparse sets
        img_format = self.config.get("extraction", {}).get("img_format", "jpg").lower()
        selected_images = list(self.dirs["frames_selected"].glob(f"*.{img_format}"))
        if len(selected_images) < 15:
            raise ValueError(f"Only {len(selected_images)} frames are selected for reconstruction. OpenMVS meshing requires at least 15 images with sufficient spatial overlap to succeed. Please lower the 'Min Sharpness' threshold in the sidebar to select more frames.")

        if self.scene_mesh_mvs.exists():
            if not force:
                print_info("Mesh surface already reconstructed. Skipping ReconstructMesh.")
                return
            else:
                print_info("Deleting stale reconstructed mesh...")
                try:
                    self.scene_mesh_mvs.unlink()
                except Exception as e:
                    print_warning(f"Could not delete {self.scene_mesh_mvs.name}: {e}")
            
        print_info("Stage 7.3: Running OpenMVS ReconstructMesh...")
        
        cmd = [
            self.reconstruct_cmd,
            "-i", str(self.scene_dense_mvs),
            "-o", str(self.scene_mesh_mvs)
        ]
        
        log_file = self.dirs["logs"] / "openmvs_reconstruct_mesh.log"
        try:
            run_command(cmd, cwd=self.openmvs_dir, log_file=log_file)
        except Exception as e:
            print_warning(f"ReconstructMesh failed to execute: {e}. Bypassing mesh reconstruction.")
            
        if not self.scene_mesh_mvs.exists():
            print_warning("No reconstructed mesh (.mvs) generated. OpenMVS meshing and texturing will be bypassed.")
            return
            
        # Copy mesh PLY if generated
        mesh_ply = self.openmvs_dir / "scene_mesh.ply"
        if mesh_ply.exists():
            shutil.copy2(mesh_ply, self.output_dir / "reconstructed_mesh.ply")
            
        print_success(f"OpenMVS mesh reconstruction complete: {self.scene_mesh_mvs}")

    def run_refine_mesh(self, force: bool = False):
        """
        Refines surface mesh details.
        """
        if not self.scene_mesh_mvs.exists():
            print_warning("No base mesh found in project. Bypassing mesh refinement.")
            return
        # Bypass refinement if disabled in config for speed optimization
        if not self.config.get("openmvs", {}).get("enable_refinement", True):
            print_info("Mesh refinement is disabled in settings. Bypassing RefineMesh.")
            if not self.scene_mesh_refined_mvs.exists() or force:
                try:
                    shutil.copy2(self.scene_mesh_mvs, self.scene_mesh_refined_mvs)
                    mesh_ply = self.output_dir / "reconstructed_mesh.ply"
                    if mesh_ply.exists():
                        shutil.copy2(mesh_ply, self.output_dir / "refined_mesh.ply")
                except Exception as e:
                    print_error(f"Failed to copy base mesh for bypassed refinement: {e}")
            return

        if self.scene_mesh_refined_mvs.exists():
            if not force:
                print_info("Mesh already refined. Skipping RefineMesh.")
                return
            else:
                print_info("Deleting stale refined mesh...")
                try:
                    self.scene_mesh_refined_mvs.unlink()
                except Exception as e:
                    print_warning(f"Could not delete {self.scene_mesh_refined_mvs.name}: {e}")
            
        print_info("Stage 7.4: Running OpenMVS RefineMesh (Extracting sub-millimetre details)...")
        
        cmd = [
            self.refine_cmd,
            "-i", str(self.scene_mesh_mvs),
            "-o", str(self.scene_mesh_refined_mvs),
            "--resolution-level", str(self.resolution_level),
            "--scales", str(self.refine_iterations)
        ]
        
        log_file = self.dirs["logs"] / "openmvs_refine_mesh.log"
        try:
            run_command(cmd, cwd=self.openmvs_dir, log_file=log_file)
        except Exception as e:
            print_warning(f"RefineMesh execution failed: {e}. Falling back to the base mesh.")
            
        if not self.scene_mesh_refined_mvs.exists():
            print_warning("RefineMesh did not output a refined MVS file. Falling back to using the base mesh.")
            try:
                shutil.copy2(self.scene_mesh_mvs, self.scene_mesh_refined_mvs)
            except Exception as copy_err:
                print_error(f"Failed to copy base mesh for refinement fallback: {copy_err}")
                raise copy_err
        else:
            # Copy refined mesh PLY if generated
            refined_ply = self.openmvs_dir / "scene_mesh_refined.ply"
            if refined_ply.exists():
                shutil.copy2(refined_ply, self.output_dir / "refined_mesh.ply")
                
        print_success("OpenMVS mesh refinement complete!")

    def run_texture_mesh(self, force: bool = False):
        """
        Applies photorealistic textures to the refined mesh.
        """
        if not self.scene_mesh_refined_mvs.exists():
            print_warning("No refined/base mesh found in project. Bypassing texturing.")
            return
        if self.textured_obj.exists():
            if not force:
                print_info("Textured mesh already exists. Skipping TextureMesh.")
                return
            else:
                print_info("Deleting stale textured mesh...")
                try:
                    self.textured_obj.unlink()
                except Exception as e:
                    print_warning(f"Could not delete {self.textured_obj.name}: {e}")
            
        print_info("Stage 7.5: Running OpenMVS TextureMesh...")
        
        # Ensure we run TextureMesh using the refined mesh
        cmd = [
            self.texture_cmd,
            "-i", str(self.scene_mesh_refined_mvs),
            "-o", str(self.textured_mvs),
            "--resolution-level", str(self.resolution_level),
            "--export-type", "obj" # OBJ exports both the geometry and JPEG texture atlas
        ]
        
        log_file = self.dirs["logs"] / "openmvs_texture_mesh.log"
        run_command(cmd, cwd=self.openmvs_dir, log_file=log_file)
        
        # Check output OBJ
        # OpenMVS usually writes tumbler_textured.obj alongside the tumbler_textured.mvs
        if not self.textured_obj.exists():
            # Sometimes OpenMVS exports the file to a slightly different name or in the CWD.
            # Let's search inside output folder for any .obj to be safe
            objs = list(self.output_dir.glob("*.obj"))
            if objs:
                print_info(f"Detected textured OBJ at: {objs[0]}")
            else:
                err_msg = f"TextureMesh finished but no textured OBJ was found at {self.textured_obj}"
                print_error(err_msg)
                raise FileNotFoundError(err_msg)
                
        print_success(f"OpenMVS texture mapping complete! Textured OBJ model generated: {self.textured_obj}")

    def reconstruct(self, force: bool = False) -> Path:
        """
        Runs the full OpenMVS reconstruction pipeline.
        """
        self.run_interface_colmap(force=force)
        self.run_densify_point_cloud(force=force)
        self.run_reconstruct_mesh(force=force)
        self.run_refine_mesh(force=force)
        self.run_texture_mesh(force=force)
        return self.textured_obj
