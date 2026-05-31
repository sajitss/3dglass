import os
import sys
import shutil
import argparse
import yaml
import logging
from pathlib import Path
from typing import Dict, Any

from src.utils import setup_logger, print_info, print_success, print_warning, print_error
from src.dependency_check import run_all_checks, check_nvidia_gpu
from src.project_manager import ProjectManager
from src.video_frame_extractor import VideoFrameExtractor
from src.frame_quality import FrameQualityFilter
from src.mask_generator import MaskGenerator
from src.colmap_runner import ColmapRunner
from src.openmvs_runner import OpenMvsRunner
from src.scale_calibration import ScaleCalibration
from src.report_generator import ReportGenerator

def load_yaml_config(config_path: Path) -> Dict[str, Any]:
    """
    Loads global config yaml, falling back to defaults if not found.
    """
    if not config_path.exists():
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def main():
    parser = argparse.ArgumentParser(
        description="Local Photogrammetry Pipeline (Open-Source Stack) - 3D Tumbler Reconstruction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--video", "-v", type=str, help="Absolute path to the input video file (e.g. C:\\Users\\saji\\Downloads\\APD.mp4)")
    parser.add_argument("--project-name", "-p", type=str, default="tumbler_reconstruction", help="Name of the project folder")
    parser.add_argument("--fps", "-f", type=float, help="Override frame extraction frame rate (FPS)")
    parser.add_argument("--min-sharpness", "-s", type=float, help="Override minimum variance of Laplacian sharpness threshold")
    parser.add_argument("--target-frames", "-t", type=int, help="Override uniform target binned downsampling frame count")
    parser.add_argument("--matcher", "-m", type=str, choices=["sequential", "exhaustive"], help="Override COLMAP matcher strategy")
    parser.add_argument("--use-gpu", "-g", type=str, choices=["true", "false"], default="true", help="Enable NVIDIA GPU CUDA acceleration")
    parser.add_argument("--stage", type=str, default="all", 
                        choices=["all", "check", "extract", "quality", "mask", "colmap", "openmvs", "scale", "report"],
                        help="Execute only a specific photogrammetry pipeline stage")
    parser.add_argument("--resume", action="store_true", help="Skip already completed stages and resume from failure")
    parser.add_argument("--scale-ref-mm", type=float, help="Specify a known real-world physical reference dimension in mm to run scaling")
    
    args = parser.parse_args()
    
    # 1. Initialize environment configurations
    workspace_dir = Path(__file__).resolve().parent
    config_path = workspace_dir / "config.yaml"
    config = load_yaml_config(config_path)
    
    # Override yaml configs with command line arguments if supplied
    if args.fps is not None:
        config.setdefault("extraction", {})["default_fps"] = args.fps
    if args.min_sharpness is not None:
        config.setdefault("quality", {})["min_sharpness"] = args.min_sharpness
    if args.target_frames is not None:
        config.setdefault("quality", {})["target_frames"] = args.target_frames
    if args.matcher is not None:
        config.setdefault("colmap", {})["matcher"] = args.matcher
        
    use_gpu_bool = (args.use_gpu == "true")
    config.setdefault("colmap", {})["use_gpu"] = use_gpu_bool
    
    # Setup initial global logger
    setup_logger()
    print_info(f"Antigravity Photogrammetry CLI Engine initialized. Workspace: {workspace_dir}")
    
    # 2. Stage 1: Dependency Verification
    dep_results = run_all_checks(config)
    if args.stage == "check":
        return
        
    if not dep_results["all_ok"]:
        print_error("System dependency checks failed. Cannot proceed with reconstruction. Fix PATH variables.")
        sys.exit(1)
        
    # 3. Stage 2: Initialize Project Workspace
    if not args.video and not args.resume:
        # If not resuming, we absolutely require video
        parser.error("--video is required to initialize a new reconstruction job!")
        
    pm = ProjectManager(workspace_dir, args.project_name)
    project_dirs = pm.create_project_structure(args.video)
    
    # Update logger to log to project's log folder
    project_log_file = project_dirs["logs"] / "pipeline.log"
    setup_logger(project_log_file)
    print_info(f"Pipeline execution logs will be mirrored to: {project_log_file}")
    
    # Load or initialize run statistics (saved in reports/run_stats.yaml)
    stats_path = project_dirs["reports"] / "run_stats.yaml"
    run_stats = {}
    if stats_path.exists():
        with open(stats_path, "r") as f:
            run_stats = yaml.safe_load(f) or {}
            
    # Gather hardware info
    gpu_ok, gpu_desc = check_nvidia_gpu()
    run_stats["gpu_info"] = gpu_desc if gpu_ok else "CPU Only"
    
    # Record starting info
    if project_dirs.get("video"):
        run_stats["video_name"] = project_dirs["video"].name
    run_stats["fps"] = config.get("extraction", {}).get("default_fps", 3)
    
    # Save statistics helper
    def save_stats():
        with open(stats_path, "w") as sf:
            yaml.dump(run_stats, sf, default_flow_style=False)
            
    save_stats()
    
    try:
        # Stage 3: Frame Extraction
        if args.stage in ["all", "extract"]:
            print_info("--- Executing Stage 3: Frame Extraction ---")
            raw_frames_dir = project_dirs["frames_raw"]
            img_format = config.get("extraction", {}).get("img_format", "jpg")
            
            # Resume logic: skip if frames already extracted
            existing = list(raw_frames_dir.glob(f"*.{img_format}"))
            if args.resume and len(existing) > 0:
                print_info(f"[RESUME] Found {len(existing)} raw frames in workspace. Skipping extraction.")
                run_stats["raw_frames_count"] = len(existing)
            else:
                extractor = VideoFrameExtractor(config, project_dirs)
                num_extracted = extractor.extract_frames(force=True)
                run_stats["raw_frames_count"] = num_extracted
                save_stats()
                
        # Stage 4: Frame Quality Filtering
        if args.stage in ["all", "quality"]:
            print_info("--- Executing Stage 4: Frame Quality Filtering ---")
            selected_dir = project_dirs["frames_selected"]
            img_format = config.get("extraction", {}).get("img_format", "jpg")
            
            # Resume logic: skip if selected folder holds frames
            existing_selected = list(selected_dir.glob(f"*.{img_format}"))
            if args.resume and len(existing_selected) > 0:
                print_info(f"[RESUME] Found {len(existing_selected)} selected frames in workspace. Skipping filter.")
                run_stats["selected_frames_count"] = len(existing_selected)
            else:
                filter_engine = FrameQualityFilter(config, project_dirs)
                num_selected = filter_engine.filter_and_downsample()
                run_stats["selected_frames_count"] = num_selected
                save_stats()
                
        # Stage 5: Foreground Masking
        if args.stage in ["all", "mask"]:
            print_info("--- Executing Stage 5: Extensible Masking ---")
            mask_engine = MaskGenerator(config, project_dirs)
            mask_engine.process_masks()
            
        # Stage 6: COLMAP Sparse and Dense Stereo
        if args.stage in ["all", "colmap"]:
            print_info("--- Executing Stage 6: COLMAP Sparse/Dense Reconstruction ---")
            colmap_runner = ColmapRunner(config, project_dirs)
            
            if args.resume:
                # Run steps individually with resume flags
                colmap_runner.run_feature_extractor(force=False)
                colmap_runner.run_matcher(force=False)
                colmap_runner.run_mapper(force=False)
                colmap_runner.run_image_undistorter(force=False)
                colmap_runner.run_patch_match_stereo(force=False)
                dense_ply = colmap_runner.run_stereo_fusion(force=False)
            else:
                dense_ply = colmap_runner.reconstruct(force=True)
                
            # Copy final fused.ply to output directory
            shutil.copy2(dense_ply, project_dirs["output"] / "dense_cloud.ply")
            
        # Stage 7: OpenMVS Meshing and Texturing
        if args.stage in ["all", "openmvs"]:
            print_info("--- Executing Stage 7: OpenMVS Meshing and Texturing ---")
            openmvs_runner = OpenMvsRunner(config, project_dirs)
            
            if args.resume:
                # OpenMVS steps individually
                openmvs_runner.run_interface_colmap(force=False)
                openmvs_runner.run_densify_point_cloud(force=False)
                openmvs_runner.run_reconstruct_mesh(force=False)
                openmvs_runner.run_refine_mesh(force=False)
                openmvs_runner.run_texture_mesh(force=False)
            else:
                openmvs_runner.reconstruct(force=True)
                
        # Stage 8: Metric Scale Calibration
        if args.stage in ["all", "scale"] or args.scale_ref_mm is not None:
            # Scale calibration runs if stage is explicitly selected OR scale parameter is supplied
            # In general, scaling is an interactive post-reconstruction step
            if args.scale_ref_mm is not None:
                print_info("--- Executing Stage 8: Scale Calibration & Post-Processing ---")
                calibrator = ScaleCalibration(config, project_dirs)
                
                # Check for output dense point cloud or mesh
                dense_ply = project_dirs["output"] / "dense_cloud.ply"
                if not dense_ply.exists():
                    dense_ply = project_dirs["output"] / "fused.ply"
                    
                if not dense_ply.exists():
                    print_error("Reconstructed dense PLY point cloud not found in outputs folder. Can't scale.")
                else:
                    try:
                        # Interactive GUI picker
                        indices = calibrator.pick_points_visually(dense_ply)
                        if len(indices) < 2:
                            print_error("Exactly two points must be picked to calculate the scaling vector. Skipping scale calibration.")
                        else:
                            scale_factor = calibrator.calculate_scale_factor(dense_ply, args.scale_ref_mm, picked_indices=indices)
                            calibrator.apply_scaling(scale_factor)
                            print_success("Scale calibration applied successfully!")
                    except Exception as ge:
                        print_warning(f"Failed to run interactive Open3D point picker: {ge}")
                        print_warning("Please use MeshLab / CloudCompare to locate coordinates and scale manually.")
            else:
                if args.stage == "scale":
                    print_warning("To scale physical model, you must supply the reference metric dimension using the CLI flag, e.g. --scale-ref-mm 200")
                    
        # Stage 9: Generate Report
        if args.stage in ["all", "report"]:
            print_info("--- Executing Stage 9: Quality & Diagnostic Report Generation ---")
            reporter = ReportGenerator(config, project_dirs)
            reporter.compile_report(run_stats)
            print_success("Photogrammetry Pipeline complete!")
            print_success(f"Verify results in: {project_dirs['output']}")
            print_success(f"Review reconstruction details at: {project_dirs['reports']}/reconstruction_report.html")
            
    except Exception as e:
        print_error(f"Pipeline crashed during execution: {e}")
        logging.exception("Pipeline error trace:")
        sys.exit(1)

if __name__ == "__main__":
    main()
