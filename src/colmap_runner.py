import os
import shutil
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from .utils import print_info, print_success, print_warning, print_error, run_command

class ColmapRunner:
    """
    Orchestrates the COLMAP reconstruction pipeline.
    Utilizes GPU-based SIFT and PatchMatch where available.
    Supports resuming from failed steps by validating existing output states.
    """
    def __init__(self, config: Dict[str, Any], project_dirs: Dict[str, Path]):
        self.config = config
        self.dirs = project_dirs
        
        # Load colmap specific configuration
        paths_config = config.get("paths", {})
        self.colmap_cmd = paths_config.get("colmap", "colmap")
        
        colmap_config = config.get("colmap", {})
        self.camera_model = colmap_config.get("camera_model", "OPENCV")
        self.use_gpu = colmap_config.get("use_gpu", True)
        self.matcher_type = colmap_config.get("matcher", "sequential")
        self.sift_max_features = colmap_config.get("sift_max_features", 8192)
        
        # Resolve target paths
        self.db_path = self.dirs["colmap"] / "database.db"
        self.image_dir = self.dirs["frames_selected"]
        self.sparse_dir = self.dirs["colmap_sparse"]
        self.dense_dir = self.dirs["colmap_dense"]
        self.mask_dir = self.dirs["masks"]
        
    def run_feature_extractor(self, force: bool = False):
        """
        Extracts SIFT features from selected images.
        """
        if self.db_path.exists():
            if not force:
                # Check if there are already images registered in the database (or just check existence)
                print_info("COLMAP database already exists. Skipping feature extraction (use force=True to re-run).")
                return
            else:
                print_info("Force-run enabled: Deleting existing COLMAP database to ensure a clean slate...")
                try:
                    self.db_path.unlink()
                except Exception as e:
                    print_warning(f"Could not delete {self.db_path}: {e}")
            
        print_info("Stage 6.1: Extracting SIFT Features...")
        
        # Check if any images exist in selected folder
        selected_images = [f for f in self.image_dir.glob("*.*") if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]]
        if not selected_images:
            raise ValueError(f"No selected images found in {self.image_dir} to perform reconstruction. Please lower the 'Min Sharpness (Laplacian Var)' threshold in the sidebar to select more frames.")
        
        
        # Build command
        cmd = [
            self.colmap_cmd, "feature_extractor",
            "--database_path", str(self.db_path),
            "--image_path", str(self.image_dir),
            "--ImageReader.camera_model", self.camera_model,
            "--SiftExtraction.max_num_features", str(self.sift_max_features)
        ]
        
        # Enable GPU if requested
        if self.use_gpu:
            cmd.extend(["--FeatureExtraction.use_gpu", "1"])
        else:
            cmd.extend(["--FeatureExtraction.use_gpu", "0"])
            
        # Check if masks exist in project
        masks = list(self.mask_dir.glob("*.png"))
        if len(masks) > 0:
            print_info(f"Detected {len(masks)} mask images. Incorporating masks into feature extraction.")
            cmd.extend(["--ImageReader.mask_path", str(self.mask_dir)])
            
        log_file = self.dirs["logs"] / "colmap_feature_extractor.log"
        run_command(cmd, log_file=log_file)
        print_success("Feature extraction complete!")

    def run_matcher(self, force: bool = False):
        """
        Performs SIFT feature matching.
        """
        log_file = self.dirs["logs"] / "colmap_matcher.log"
        
        # Simple check if matching already happened (if db is larger than a tiny size, we assume matches exist)
        # To be completely safe, we look at log existence or let user force it
        if log_file.exists() and not force:
            print_info("Matching log already exists. Skipping feature matching (use force=True to re-run).")
            return
            
        print_info(f"Stage 6.2: Running COLMAP Feature Matching ({self.matcher_type})...")
        
        # Determine matcher command
        matcher_cmd = "sequential_matcher" if self.matcher_type == "sequential" else "exhaustive_matcher"
        
        cmd = [
            self.colmap_cmd, matcher_cmd,
            "--database_path", str(self.db_path)
        ]
        
        # Enable GPU matching if requested
        if self.use_gpu:
            cmd.extend(["--FeatureMatching.use_gpu", "1"])
        else:
            cmd.extend(["--FeatureMatching.use_gpu", "0"])
            
        # Add circular/loop matching if using sequential
        if self.matcher_type == "sequential":
            cmd.extend(["--SequentialMatching.loop_detection", "1"])
            
        run_command(cmd, log_file=log_file)
        print_success("Feature matching complete!")

    def run_mapper(self, force: bool = False):
        """
        Creates sparse 3D reconstruction (bundle adjustment).
        """
        # Check if reconstruction already exists
        # COLMAP mapper creates subfolders 0, 1, 2... for independent models.
        reconstruction_subdirs = list(self.sparse_dir.glob("0"))
        if reconstruction_subdirs and not force:
            print_info("Sparse reconstruction model '0' already exists. Skipping mapping.")
            return
            
        print_info("Stage 6.3: Running COLMAP Mapper (Sparse Reconstruction)...")
        
        # Clear sparse directory to avoid errors if mapping failed previously
        if self.sparse_dir.exists() and force:
            shutil.rmtree(self.sparse_dir)
            self.sparse_dir.mkdir(exist_ok=True)
            
        cmd = [
            self.colmap_cmd, "mapper",
            "--database_path", str(self.db_path),
            "--image_path", str(self.image_dir),
            "--output_path", str(self.sparse_dir)
        ]
        
        log_file = self.dirs["logs"] / "colmap_mapper.log"
        run_command(cmd, log_file=log_file)
        
        # Verify mapper output
        subdirs = list(self.sparse_dir.glob("*"))
        if not subdirs:
            err_msg = "COLMAP Mapper completed but produced no sparse sub-models. Image alignment failed. Check image quality/overlap."
            print_error(err_msg)
            raise RuntimeError(err_msg)
            
        print_success(f"Sparse mapping complete! Created {len(subdirs)} sparse sub-models in {self.sparse_dir}")

    def run_image_undistorter(self, force: bool = False) -> Path:
        """
        Undistorts images using sparse reconstruction calibration parameters.
        Returns the path to the undistorted/dense workspace.
        """
        subdirs = [d for d in self.sparse_dir.glob("*") if d.is_dir()]
        if not subdirs:
            err_msg = "No sparse reconstruction found. Run mapper first."
            print_error(err_msg)
            raise FileNotFoundError(err_msg)

        # Select the best model (the one with the largest points3D file size)
        best_model_path = None
        max_points_size = -1
        for d in subdirs:
            bin_file = d / "points3D.bin"
            txt_file = d / "points3D.txt"
            size = 0
            if bin_file.exists():
                size = bin_file.stat().st_size
            elif txt_file.exists():
                size = txt_file.stat().st_size
            if size > max_points_size:
                max_points_size = size
                best_model_path = d
                
        input_model_path = best_model_path if best_model_path else (self.sparse_dir / "0")
            
        # Check if undistortion already happened
        # Undistorter generates 'images', 'sparse', 'stereo' inside dense folder
        undistorted_images = self.dense_dir / "images"
        if undistorted_images.exists() and len(list(undistorted_images.glob("*"))) > 0 and not force:
            print_info("Undistorted workspace already exists. Skipping image undistortion.")
            return self.dense_dir
            
        print_info("Stage 6.4: Running COLMAP Image Undistorter...")
        
        if self.dense_dir.exists() and force:
            shutil.rmtree(self.dense_dir)
            self.dense_dir.mkdir(exist_ok=True)
            
        cmd = [
            self.colmap_cmd, "image_undistorter",
            "--image_path", str(self.image_dir),
            "--input_path", str(input_model_path),
            "--output_path", str(self.dense_dir),
            "--output_type", "COLMAP"
        ]
        
        log_file = self.dirs["logs"] / "colmap_undistorter.log"
        run_command(cmd, log_file=log_file)
        print_success(f"Image undistortion complete! Workspace prepared at: {self.dense_dir}")
        return self.dense_dir

    def run_patch_match_stereo(self, force: bool = False):
        """
        Estimates depth maps using PatchMatch stereo.
        Highly intensive, GPU-recommended.
        """
        # Check if stereo depth files already exist
        stereo_dir = self.dense_dir / "stereo"
        depth_maps = list(stereo_dir.glob("*.depth.photometric.bin")) if stereo_dir.exists() else []
        
        if depth_maps and not force:
            print_info(f"Found {len(depth_maps)} pre-computed depth maps in dense workspace. Skipping PatchMatch stereo.")
            return
            
        print_info("Stage 6.5: Running COLMAP Patch Match Stereo (Depth Map Estimation)...")
        print_warning("This is a highly intensive GPU computation and may take a few minutes.")
        
        cmd = [
            self.colmap_cmd, "patch_match_stereo",
            "--workspace_path", str(self.dense_dir),
            "--workspace_format", "COLMAP",
            "--PatchMatchStereo.geom_consistency", "true"
        ]
        
        # Inject max image size if configured to accelerate stereo estimation
        pm_max_size = self.config.get("colmap", {}).get("patch_match_max_image_size", -1)
        if pm_max_size != -1:
            cmd.extend(["--PatchMatchStereo.max_image_size", str(pm_max_size)])
        
        # PatchMatch in COLMAP requires GPU by default. SiftMatching.use_gpu config does not affect this,
        # but running on Windows RTX 4060 will succeed automatically via CUDA.
        log_file = self.dirs["logs"] / "colmap_patch_match.log"
        run_command(cmd, log_file=log_file)
        print_success("PatchMatch Stereo depth mapping complete!")

    def run_stereo_fusion(self, force: bool = False) -> Path:
        """
        Fuses depth maps into a single dense 3D point cloud (.ply).
        """
        output_ply = self.dirs["output"] / "fused.ply"
        if output_ply.exists() and not force:
            print_info(f"Dense fused cloud already exists at: {output_ply}. Skipping stereo fusion.")
            return output_ply
            
        print_info("Stage 6.6: Running COLMAP Stereo Fusion (Dense Point Cloud Generation)...")
        
        cmd = [
            self.colmap_cmd, "stereo_fusion",
            "--workspace_path", str(self.dense_dir),
            "--workspace_format", "COLMAP",
            "--input_type", "geometric",
            "--output_path", str(output_ply)
        ]
        
        log_file = self.dirs["logs"] / "colmap_stereo_fusion.log"
        run_command(cmd, log_file=log_file)
        
        if not output_ply.exists():
            err_msg = f"COLMAP Stereo Fusion finished but did not write output file: {output_ply}"
            print_error(err_msg)
            raise FileNotFoundError(err_msg)
            
        print_success(f"Stereo fusion complete! Dense point cloud generated: {output_ply}")
        return output_ply

    def reconstruct(self, force: bool = False) -> Path:
        """
        Runs the full COLMAP reconstruction pipeline sequentially.
        """
        self.run_feature_extractor(force=force)
        self.run_matcher(force=force)
        self.run_mapper(force=force)
        self.run_image_undistorter(force=force)
        self.run_patch_match_stereo(force=force)
        return self.run_stereo_fusion(force=force)
