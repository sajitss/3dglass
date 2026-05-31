import os
import sys
import shutil
from pathlib import Path
from typing import Dict, Any, List

# Add workspace to path
workspace_dir = Path(__file__).resolve().parent
if str(workspace_dir) not in sys.path:
    sys.path.append(str(workspace_dir))

import streamlit as st

# Check core dependencies first
try:
    import yaml
    import pandas as pd
    import numpy as np
    import cv2
    import matplotlib.pyplot as plt
except ImportError as e:
    st.set_page_config(page_title="Antigravity Photogrammetry - Dependency Setup", page_icon="🔌")
    st.error(f"❌ Missing Python Package: {e}")
    st.markdown(f"""
    ## 🔌 How to Fix:
    The application is running in an environment where your Python requirements are not fully installed.
    
    Please follow these steps in your PowerShell terminal:
    
    1. **Stop the current Streamlit app** (press `Ctrl + C` in the PowerShell window).
    2. **Activate your project virtual environment**:
       ```powershell
       .\\venv\\Scripts\\activate
       ```
    3. **Install the dependencies**:
       ```powershell
       pip install -r requirements.txt
       ```
    4. **Restart the dashboard**:
       ```powershell
       streamlit run streamlit_app.py
       ```
    """)
    st.stop()

from src.utils import setup_logger, print_info
from src.dependency_check import run_all_checks, check_nvidia_gpu
from src.project_manager import ProjectManager
from src.video_frame_extractor import VideoFrameExtractor
from src.frame_quality import FrameQualityFilter
from src.mask_generator import MaskGenerator
from src.colmap_runner import ColmapRunner
from src.openmvs_runner import OpenMvsRunner
from src.report_generator import ReportGenerator

# Gracefully handle open3d/trimesh import for metric scaling calibration
try:
    from src.scale_calibration import ScaleCalibration
    scale_calibration_available = True
    scale_import_error = None
except ImportError as e:
    ScaleCalibration = None
    scale_calibration_available = False
    scale_import_error = str(e)

# Page config
st.set_page_config(
    page_title="Antigravity Photogrammetry Studio",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling
st.markdown("""
<style>
    .main-header {
        font-family: 'Outfit', sans-serif;
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 24px;
        border-radius: 12px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .main-header h1 {
        margin: 0;
        font-weight: 700;
        font-size: 2.2rem;
    }
    .main-header p {
        margin: 8px 0 0 0;
        opacity: 0.9;
        font-size: 1rem;
    }
    .badge {
        padding: 4px 10px;
        border-radius: 4px;
        font-size: 0.85em;
        font-weight: bold;
        color: white;
    }
    .badge-ok { background-color: #2e7d32; }
    .badge-warn { background-color: #ef6c00; }
    .badge-fail { background-color: #c62828; }
    .terminal-container {
        font-family: 'Consolas', 'Courier New', Courier, monospace;
        background-color: #0d1117;
        color: #c9d1d9;
        padding: 16px;
        border-radius: 8px;
        height: 250px;
        overflow-y: auto;
        border: 1px solid #30363d;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

# App Title Header
st.markdown("""
<div class="main-header">
    <h1>🔮 Antigravity Photogrammetry Studio</h1>
    <p>Local 3D Object Reconstruction & Millimetre Scale Calibration Engine (RTX 4060 Accelerated)</p>
</div>
""", unsafe_allow_html=True)

# Session States initialization
if "pipeline_running" not in st.session_state:
    st.session_state.pipeline_running = False
if "terminal_logs" not in st.session_state:
    st.session_state.terminal_logs = []
if "active_stage" not in st.session_state:
    st.session_state.active_stage = "Idle"

# 1. Sidebar - Workspace & Projects
st.sidebar.title("🗂️ Workspace Manager")

# Load Configuration
config_path = workspace_dir / "config.yaml"
config = {}
if config_path.exists():
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

# Gather projects
projects_dir = workspace_dir / "projects"
projects_dir.mkdir(exist_ok=True)
project_list = [d.name for d in projects_dir.iterdir() if d.is_dir()]

# Project selector/creator
project_mode = st.sidebar.radio("Project Action", ["Select Existing", "Create New"])
selected_project = None

if project_mode == "Select Existing":
    if project_list:
        selected_project = st.sidebar.selectbox("Active Reconstruction Project", project_list)
    else:
        st.sidebar.info("No projects found in workspace. Select 'Create New'.")
        project_mode = "Create New"

if project_mode == "Create New":
    new_project_name = st.sidebar.text_input("New Project Name", placeholder="e.g. APD")
    video_file_input = st.sidebar.text_input("Local Video Path (MP4)", placeholder="C:\\Users\\saji\\Downloads\\APD.mp4")
    
    if st.sidebar.button("✨ Initialize Project", use_container_width=True):
        if not new_project_name.strip():
            st.sidebar.error("Project name cannot be empty.")
        elif not video_file_input.strip() or not Path(video_file_input).exists():
            st.sidebar.error("Please enter a valid local MP4 video file path.")
        else:
            try:
                pm = ProjectManager(workspace_dir, new_project_name.strip())
                pm.create_project_structure(video_file_input.strip())
                st.sidebar.success(f"Project '{new_project_name}' created!")
                st.rerun() if hasattr(st, "rerun") else st.experimental_rerun()
            except Exception as e:
                st.sidebar.error(f"Failed to create project: {e}")

# If we have an active project, initialize project manager
if selected_project:
    pm = ProjectManager(workspace_dir, selected_project)
    # Ensure project structure is loaded/created and the existing video is auto-detected
    project_dirs = pm.create_project_structure()
    
    # Save project path info
    st.sidebar.markdown(f"📁 **Project Root**: `{project_dirs['root']}`")
    
    # Show detected video or prompt to select one
    if project_dirs.get("video"):
        st.sidebar.success(f"🎥 **Active Video**: `{project_dirs['video'].name}`")
        
        # Option to change/replace the video
        with st.sidebar.expander("🔄 Change Video File"):
            new_video_path = st.text_input("New Video Path (MP4)", key="change_video_path")
            if st.button("Update Video", use_container_width=True, key="change_video_btn"):
                if new_video_path.strip() and Path(new_video_path).exists():
                    try:
                        # Delete existing files in input folder to replace
                        for f in project_dirs["input"].glob("*.*"):
                            f.unlink()
                        pm.create_project_structure(new_video_path.strip())
                        st.sidebar.success("Video updated successfully!")
                        st.rerun() if hasattr(st, "rerun") else st.experimental_rerun()
                    except Exception as e:
                        st.error(f"Failed to update video: {e}")
                else:
                    st.error("Please enter a valid local MP4 video file path.")
    else:
        st.sidebar.warning("⚠️ **No video found in project!**")
        import_video_path = st.sidebar.text_input("Local Video Path (MP4)", placeholder="C:\\path\\to\\video.mp4", key="import_video_path")
        if st.sidebar.button("📥 Import Video", use_container_width=True, key="import_video_btn"):
            if import_video_path.strip() and Path(import_video_path).exists():
                try:
                    pm.create_project_structure(import_video_path.strip())
                    st.sidebar.success("Video imported successfully!")
                    st.rerun() if hasattr(st, "rerun") else st.experimental_rerun()
                except Exception as e:
                    st.error(f"Failed to import video: {e}")
            else:
                st.sidebar.error("Please enter a valid local MP4 video file path.")
    
    # 2. Sidebar - Global Parameter Configs
    st.sidebar.title("⚙️ Reconstruction Settings")
    
    # Extraction Config
    st.sidebar.markdown("### 📽️ Frame Extraction")
    fps = st.sidebar.slider("Extraction FPS", 0.5, 10.0, float(config.get("extraction", {}).get("default_fps", 3.0)), step=0.5)
    img_format = st.sidebar.selectbox("Extraction Format", ["jpg", "png"], index=0 if config.get("extraction", {}).get("img_format", "jpg") == "jpg" else 1)
    
    # Quality Filters
    st.sidebar.markdown("### 🔍 Image Quality Checks")
    min_sharpness = st.sidebar.slider("Min Sharpness (Laplacian Var)", 20.0, 300.0, float(config.get("quality", {}).get("min_sharpness", 100.0)), step=5.0)
    target_frames = st.sidebar.slider("Target Reconstruction Frames", 50, 400, int(config.get("quality", {}).get("target_frames", 200)), step=10)
    
    # COLMAP Config
    st.sidebar.markdown("### 📐 COLMAP Matcher")
    matcher_type = st.sidebar.selectbox("Matcher Mode", ["sequential", "exhaustive"], index=0 if config.get("colmap", {}).get("matcher", "sequential") == "sequential" else 1)
    use_gpu = st.sidebar.checkbox("Enable CUDA GPU SIFT", value=config.get("colmap", {}).get("use_gpu", True))
    camera_model = st.sidebar.selectbox("COLMAP Camera model", ["OPENCV", "PINHOLE", "SIMPLE_RADIAL"], index=0)
    
    # Advanced Speed/Quality Tuning
    sift_max_features = st.sidebar.slider("Max SIFT Features", 1024, 8192, int(config.get("colmap", {}).get("sift_max_features", 8192)), step=1024)
    pm_max_size_sel = st.sidebar.selectbox("PatchMatch Max Image Size", ["Full Resolution", "1000", "1200", "1600"], index=0)
    pm_max_size = -1 if pm_max_size_sel == "Full Resolution" else int(pm_max_size_sel)
    
    # OpenMVS Config
    st.sidebar.markdown("### 🔮 OpenMVS Meshing")
    mvs_res_level = st.sidebar.slider("OpenMVS Resolution Level", 1, 4, int(config.get("openmvs", {}).get("resolution_level", 1)), step=1, help="Higher numbers downsample images (e.g. 2 is quarter resolution), speeding up meshing dramatically.")
    enable_refinement = st.sidebar.checkbox("Enable Mesh Refinement", value=config.get("openmvs", {}).get("enable_refinement", True), help="Refinement extracts sub-millimetre details but is very slow.")
    
    # Save configs to session/runtime dictionary
    runtime_config = {
        "paths": config.get("paths", {}),
        "extraction": {
            "default_fps": fps,
            "img_format": img_format,
            "jpeg_quality": config.get("extraction", {}).get("jpeg_quality", 2)
        },
        "quality": {
            "min_sharpness": min_sharpness,
            "target_frames": target_frames,
            "exposure_dark_threshold": config.get("quality", {}).get("exposure_dark_threshold", 15),
            "exposure_dark_limit": config.get("quality", {}).get("exposure_dark_limit", 0.15),
            "exposure_bright_threshold": config.get("quality", {}).get("exposure_bright_threshold", 240),
            "exposure_bright_limit": config.get("quality", {}).get("exposure_bright_limit", 0.15)
        },
        "masking": config.get("masking", {"enable_auto_mask": False, "background_color": [255, 255, 255]}),
        "colmap": {
            "camera_model": camera_model,
            "use_gpu": use_gpu,
            "matcher": matcher_type,
            "sift_max_features": sift_max_features,
            "patch_match_max_image_size": pm_max_size
        },
        "openmvs": {
            "resolution_level": mvs_res_level,
            "min_point_distance": config.get("openmvs", {}).get("min_point_distance", 2.0),
            "refine_iterations": config.get("openmvs", {}).get("refine_iterations", 3),
            "texture_resolution": config.get("openmvs", {}).get("texture_resolution", 4096),
            "enable_refinement": enable_refinement
        }
    }
    
    # Main visual layout tabs
    tab_status, tab_recon, tab_quality, tab_scale, tab_reports = st.tabs([
        "🔌 Dependency Status", 
        "🛠️ Pipeline Execution", 
        "📊 Quality Explorer", 
        "📏 Metric Scale Calibration", 
        "📂 Deliverables & Reports"
    ])
    
    # --- TAB 1: DEPENDENCY STATUS ---
    with tab_status:
        st.subheader("🔌 System Dependencies & CUDA Compatibility")
        st.write("Verifying path variables and GPU execution environment on this target machine:")
        
        # Execute checks
        dep = run_all_checks(runtime_config)
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("### Core Utilities")
            ffmpeg_status = '<span class="badge badge-ok">Available</span>' if dep['ffmpeg']['ok'] else '<span class="badge badge-fail">Missing</span>'
            st.markdown(f"**FFmpeg**: {ffmpeg_status}", unsafe_allow_html=True)
            st.caption(f"Command: `{dep['ffmpeg']['cmd']}` | `{dep['ffmpeg']['info']}`")
            
            colmap_status = '<span class="badge badge-ok">Available</span>' if dep['colmap']['ok'] else '<span class="badge badge-fail">Missing</span>'
            st.markdown(f"**COLMAP**: {colmap_status}", unsafe_allow_html=True)
            st.caption(f"Command: `{dep['colmap']['cmd']}` | `{dep['colmap']['info']}`")
            
        with c2:
            st.markdown("### OpenMVS Binaries")
            for bin_name, bin_res in dep['openmvs'].items():
                bin_status = '<span class="badge badge-ok">Available</span>' if bin_res['ok'] else '<span class="badge badge-fail">Missing</span>'
                st.markdown(f"**{bin_name}**: {bin_status}", unsafe_allow_html=True)
                st.caption(f"Path command: `{bin_res['cmd']}`")
                
        with c3:
            st.markdown("### Hardware Acceleration")
            gpu_status = '<span class="badge badge-ok">Detected</span>' if dep['gpu']['ok'] else '<span class="badge badge-warn">Not Detected (CPU Only)</span>'
            st.markdown(f"**NVIDIA CUDA GPU**: {gpu_status}", unsafe_allow_html=True)
            st.caption(f"Diagnostic: `{dep['gpu']['info']}`")
            
        if not dep["all_ok"]:
            st.error("⚠️ Some core command line dependencies are not available in your PATH. Please configure them before starting the reconstruction.")
            st.info("💡 **Windows Setup Guide**: Add folders containing `ffmpeg.exe`, `colmap.exe`, and OpenMVS executables to your System Environment variables.")
        else:
            st.success("🎉 All photogrammetry and mapping dependencies are successfully configured and ready for execution!")

    # --- TAB 2: PIPELINE EXECUTION ---
    with tab_recon:
        st.subheader("🛠️ Pipeline Execution Dashboard")
        
        # Check existing files
        raw_frames = list(project_dirs["frames_raw"].glob(f"*.{img_format}"))
        selected_frames = list(project_dirs["frames_selected"].glob(f"*.{img_format}"))
        fused_ply = project_dirs["output"] / "dense_cloud.ply"
        if not fused_ply.exists():
            fused_ply = project_dirs["output"] / "fused.ply"
        textured_obj = project_dirs["output"] / "tumbler_textured.obj"
        scaled_stl = project_dirs["output"] / "tumbler_mesh_scaled.stl"
        
        # Grid of current steps statuses
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Raw Frames", len(raw_frames))
        s2.metric("Selected Frames", len(selected_frames))
        s3.metric("Sparse Fusion (.ply)", "Done" if fused_ply.exists() else "Missing")
        s4.metric("Textured Mesh (.obj)", "Done" if textured_obj.exists() else "Missing")
        s5.metric("Metric STL Mesh", "Scaled" if scaled_stl.exists() else "Unscaled")
        
        # Resumable Pipeline Button Triggers
        st.write("---")
        st.markdown("### Run Pipeline Stages")
        st.write("Run the full sequence or execute particular stages. If 'Resume' is enabled, successfully computed stages are bypassed.")
        
        resume_flag = st.checkbox("🔄 Enable Resume-from-Stage Mode", value=True, help="Skips stages that have already generated their target files.")
        
        # Logging UI
        log_stdout_container = st.empty()
        
        # Stage buttons
        col_btn1, col_btn2, col_btn3, col_btn4 = st.columns(4)
        
        def redirect_log_to_terminal(msg: str):
            st.session_state.terminal_logs.append(msg)
            # Cap logs
            if len(st.session_state.terminal_logs) > 50:
                st.session_state.terminal_logs.pop(0)
            log_stdout_container.markdown(
                f"<div class='terminal-container'>"
                f"{'<br>'.join(st.session_state.terminal_logs)}"
                f"</div>", 
                unsafe_allow_html=True
            )
            
        # Helper to execute shell logic
        def run_stage_and_log(stage_name: str):
            st.session_state.pipeline_running = True
            st.session_state.terminal_logs = []
            setup_logger(project_dirs["logs"] / f"ui_{stage_name}.log")
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                stats_path = project_dirs["reports"] / "run_stats.yaml"
                run_stats = {}
                if stats_path.exists():
                    with open(stats_path, "r") as f:
                        run_stats = yaml.safe_load(f) or {}
                        
                run_stats["gpu_info"] = dep["gpu"]["info"] if dep["gpu"]["ok"] else "CPU Only"
                if project_dirs.get("video"):
                    run_stats["video_name"] = project_dirs["video"].name
                run_stats["fps"] = runtime_config["extraction"]["default_fps"]
                
                # Executing stages
                if stage_name == "full" or stage_name == "extract":
                    status_text.write("🎬 Stage 3: Extracting raw video frames using FFmpeg...")
                    progress_bar.progress(10)
                    extractor = VideoFrameExtractor(runtime_config, project_dirs)
                    num_raw = extractor.extract_frames(force=not resume_flag)
                    run_stats["raw_frames_count"] = num_raw
                    status_text.write(f"✅ Extracted {num_raw} raw frames!")
                    
                if stage_name == "full" or stage_name == "quality":
                    status_text.write("📊 Stage 4: Filtering blurry and over/underexposed frames...")
                    progress_bar.progress(25)
                    filter_engine = FrameQualityFilter(runtime_config, project_dirs)
                    num_selected = filter_engine.filter_and_downsample()
                    run_stats["selected_frames_count"] = num_selected
                    if num_selected == 0:
                        raise ValueError("No frames were selected for reconstruction! The 'Min Sharpness (Laplacian Var)' threshold is too high for this video. Please lower the sharpness threshold in the sidebar (e.g. to 50 or 60) and try again.")
                    status_text.write(f"✅ Selected {num_selected} sharp, uniform frames!")
                    
                if stage_name == "full" or stage_name == "colmap":
                    status_text.write("📐 Stage 6: Running SIFT, matching, and COLMAP reconstruction (GPU CUDA)...")
                    progress_bar.progress(45)
                    colmap_runner = ColmapRunner(runtime_config, project_dirs)
                    
                    if resume_flag:
                        colmap_runner.run_feature_extractor(force=False)
                        colmap_runner.run_matcher(force=False)
                        colmap_runner.run_mapper(force=False)
                        colmap_runner.run_image_undistorter(force=False)
                        colmap_runner.run_patch_match_stereo(force=False)
                        dense_ply = colmap_runner.run_stereo_fusion(force=False)
                    else:
                        dense_ply = colmap_runner.reconstruct(force=True)
                        
                    shutil.copy2(dense_ply, project_dirs["output"] / "dense_cloud.ply")
                    status_text.write("✅ COLMAP dense point cloud reconstruction finished!")
                    
                if stage_name == "full" or stage_name == "openmvs":
                    # Check if selected frames count is too low for meshing
                    num_selected = len(list(project_dirs["frames_selected"].glob(f"*.{img_format}")))
                    if num_selected < 15:
                        raise ValueError(f"Only {num_selected} frames are selected for reconstruction. OpenMVS meshing requires at least 15 images with sufficient spatial overlap to succeed. Please lower the 'Min Sharpness (Laplacian Var)' threshold in the sidebar (e.g. to 35 or 40) to select more frames.")
                        
                    status_text.write("🔮 Stage 7: Densifying, Meshing, Refining, and Texturing with OpenMVS...")
                    progress_bar.progress(75)
                    openmvs_runner = OpenMvsRunner(runtime_config, project_dirs)
                    
                    if resume_flag:
                        openmvs_runner.run_interface_colmap(force=False)
                        openmvs_runner.run_densify_point_cloud(force=False)
                        openmvs_runner.run_reconstruct_mesh(force=False)
                        openmvs_runner.run_refine_mesh(force=False)
                        openmvs_runner.run_texture_mesh(force=False)
                    else:
                        openmvs_runner.reconstruct(force=True)
                        
                    status_text.write("✅ OpenMVS textured model meshes successfully created!")
                    
                if stage_name == "full" or stage_name == "report":
                    status_text.write("📂 Compilation: Compiling calibration quality and run reports...")
                    progress_bar.progress(95)
                    reporter = ReportGenerator(runtime_config, project_dirs)
                    reporter.compile_report(run_stats)
                    status_text.write("✅ Reports successfully compiled!")
                    
                progress_bar.progress(100)
                st.success(f"Stage '{stage_name.capitalize()}' completed successfully!")
                
                # Write stats
                with open(stats_path, "w") as sf:
                    yaml.dump(run_stats, sf, default_flow_style=False)
                    
            except Exception as ex:
                st.error(f"Pipeline error in stage '{stage_name}': {ex}")
            finally:
                st.session_state.pipeline_running = False
                
        # Layout controls
        if col_btn1.button("🎥 Run Preprocessing", help="Extract and filter raw frames", use_container_width=True):
            with st.spinner("Extracting & evaluating..."):
                run_stage_and_log("extract")
                run_stage_and_log("quality")
                
        if col_btn2.button("📐 Run COLMAP (GPU)", help="Run SIFT registration & MVS stereo", use_container_width=True):
            with st.spinner("Reconstructing sparse/dense point cloud..."):
                run_stage_and_log("colmap")
                
        if col_btn3.button("🔮 Run OpenMVS Meshing", help="Run OpenMVS densification & photo texturing", use_container_width=True):
            with st.spinner("Generating textured surface mesh..."):
                run_stage_and_log("openmvs")
                run_stage_and_log("report")
                
        if col_btn4.button("⚡ Run Full Pipeline", help="Execute the entire pipeline end-to-end", use_container_width=True):
            with st.spinner("Running complete photogrammetry engine..."):
                run_stage_and_log("full")

    # --- TAB 3: QUALITY EXPLORER ---
    with tab_quality:
        st.subheader("📊 Quality Explorer Dashboard")
        
        csv_report = project_dirs["reports"] / "frame_quality_report.csv"
        if not csv_report.exists():
            st.info("No frame quality report found. Please run the preprocessing/quality filtering stage first.")
        else:
            df_report = pd.read_csv(csv_report)
            
            # Overview Metrics
            num_total = len(df_report)
            num_selected = len(df_report[df_report["selected"] == True])
            ratio = num_selected / num_total if num_total > 0 else 0
            
            qcol1, qcol2, qcol3 = st.columns(3)
            qcol1.metric("Analyzed Frames", num_total)
            qcol2.metric("Selected Frames", num_selected)
            qcol3.metric("Selection Ratio", f"{ratio * 100:.1f}%")
            
            # Interactive matplotlib chart
            st.markdown("### Sharpness Score Profile")
            st.write("Variance of Laplacian sharpness scores plotted across temporal order. Frame selections are uniformly binned to cover a perfect 360-orbit.")
            
            fig, ax = plt.subplots(figsize=(12, 4))
            ax.plot(df_report.index, df_report["sharpness_score"], color="#90caf9", label="Frame Sharpness")
            
            # Highlight selected frames
            selected_df = df_report[df_report["selected"] == True]
            ax.scatter(selected_df.index, selected_df["sharpness_score"], color="#2e7d32", label="Selected Frames", s=15, zorder=5)
            
            # Horizontal line for sharpness threshold
            ax.axhline(y=min_sharpness, color="#c62828", linestyle="--", label=f"Blur Threshold ({min_sharpness})")
            
            ax.set_xlabel("Frame Sequence Index")
            ax.set_ylabel("Sharpness (Laplacian Var)")
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            
            # Frame Quality Data Table
            st.markdown("### Frame Records List")
            st.dataframe(df_report[["frame_name", "sharpness_score", "selected", "reason"]], use_container_width=True)

    # --- TAB 4: METRIC SCALE CALIBRATION ---
    with tab_scale:
        st.subheader("📏 Real-world Physical Scale Calibration")
        st.write("Arbitrary photogrammetry coordinates must be converted to physical units (millimetres) using a known dimension.")
        
        if not scale_calibration_available:
            st.error(f"⚠️ Metric scale calibration is currently unavailable: `No module named '{scale_import_error}'`.")
            st.info("""
            💡 **How to Fix**:
            To enable visual and mathematical point-to-point scaling, please install `open3d` and `trimesh` in your Python environment:
            
            ```powershell
            pip install open3d trimesh
            ```
            """)
        else:
            # Load mesh or point cloud to preview if possible
            dense_ply = project_dirs["output"] / "dense_cloud.ply"
            if not dense_ply.exists():
                dense_ply = project_dirs["output"] / "fused.ply"
                
            if not dense_ply.exists():
                st.warning("⚠️ No dense 3D point cloud Deliverable (fused.ply) found. Reconstruct first to enable scaling.")
            else:
                st.success("✅ Dense Point Cloud available for calibration.")
            
            # Form for scaling inputs
            st.markdown("### Physical Scale Input")
            
            physical_dim = st.number_input(
                "Known Reference Dimension in millimetres (mm)", 
                min_value=1.0, 
                value=200.0, 
                step=1.0,
                help="e.g. Height of the tumbler in millimetres, top outer rim diameter, or spacing between visible markers."
            )
            
            st.info("💡 **Visual Interactive Picker**: Click the button below to launch the Open3D visual window on your laptop. Orbit and press **Shift + LeftClick** on exactly two features (e.g. base corner and rim corner). Close the window to compute.")
            
            # GUI visual picker trigger
            if st.button("🖱️ Open Interactive 3D Point Picker", type="primary"):
                try:
                    calibrator = ScaleCalibration(runtime_config, project_dirs)
                    indices = calibrator.pick_points_visually(dense_ply)
                    
                    if len(indices) < 2:
                        st.error("⚠️ Picked indices is less than 2. You must pick exactly two distinct coordinates to scale.")
                    else:
                        st.write("Calculating scaling metrics...")
                        scale_factor = calibrator.calculate_scale_factor(dense_ply, physical_dim, picked_indices=indices)
                        calibrator.apply_scaling(scale_factor)
                        st.success(f"🎉 Model scaled successfully! Scale factor: {scale_factor:.6e}. Deliverables generated: STL, OBJ, PLY mesh!")
                        st.rerun() if hasattr(st, "rerun") else st.experimental_rerun()
                except Exception as ex_gui:
                    st.error(f"Interactive point picker failed (requires GUI environment): {ex_gui}")
                    st.info("Headless Fallback: If you are running Streamlit inside a Docker container or over SSH, use the manual coordinate coordinates inputs below.")
            
            # Manual fallback
            st.markdown("---")
            st.markdown("### 🧮 Headless / Manual Coordinate Scaling")
            st.write("Input two exact 3D coordinates (x,y,z) of the features measured in MeshLab or CloudCompare:")
            
            col_x1, col_y1, col_z1 = st.columns(3)
            x1 = col_x1.number_input("Point 1 - X", value=0.0, step=0.0001, format="%.5f")
            y1 = col_y1.number_input("Point 1 - Y", value=0.0, step=0.0001, format="%.5f")
            z1 = col_z1.number_input("Point 1 - Z", value=0.0, step=0.0001, format="%.5f")
            
            col_x2, col_y2, col_z2 = st.columns(3)
            x2 = col_x2.number_input("Point 2 - X", value=0.0, step=0.0001, format="%.5f")
            y2 = col_y2.number_input("Point 2 - Y", value=0.0, step=0.0001, format="%.5f")
            z2 = col_z2.number_input("Point 2 - Z", value=0.0, step=0.0001, format="%.5f")
            
            if st.button("Apply Manual Mathematical Scaling"):
                p1 = np.array([x1, y1, z1])
                p2 = np.array([x2, y2, z2])
                
                if np.all(p1 == 0) and np.all(p2 == 0):
                    st.error("Please input valid non-zero 3D coordinates.")
                else:
                    calibrator = ScaleCalibration(runtime_config, project_dirs)
                    scale_factor = calibrator.calculate_scale_factor(
                        dense_ply, 
                        physical_dim, 
                        manual_coords=(p1, p2)
                    )
                    calibrator.apply_scaling(scale_factor)
                    st.success(f"🎉 Model scaled successfully using manual coordinates! Scale factor: {scale_factor:.6e}")
                    st.rerun() if hasattr(st, "rerun") else st.experimental_rerun()

    # --- TAB 5: DELIVERABLES & REPORTS ---
    with tab_reports:
        st.subheader("📂 Reconstruction Output Deliverables")
        
        # Display completed models
        st.markdown("### Output Directory Deliverables")
        
        output_files = list(project_dirs["output"].glob("*.*"))
        
        if not output_files:
            st.info("No reconstruction deliverables compiled yet. Run the pipeline.")
        else:
            deliv_data = []
            for f in output_files:
                # Human readable size
                size = f.stat().st_size
                for unit in ['B', 'KB', 'MB', 'GB']:
                    if size < 1024.0:
                        size_str = f"{size:.2f} {unit}"
                        break
                    size /= 1024.0
                else:
                    size_str = f"{size:.2f} TB"
                    
                deliv_data.append({
                    "Deliverable Name": f.name,
                    "Format": f.suffix.upper()[1:],
                    "File Size": size_str,
                    "Absolute Path": str(f)
                })
                
            st.table(pd.DataFrame(deliv_data))
            
            # HTML Report Visualizer
            html_report = project_dirs["reports"] / "reconstruction_report.html"
            if html_report.exists():
                st.markdown("---")
                st.markdown("### 📜 Reconstruction Report Preview")
                
                # Load and render report inside streamlit
                with open(html_report, "r", encoding="utf-8") as f:
                    html_content = f.read()
                    
                st.components.v1.html(html_content, height=600, scrolling=True)
