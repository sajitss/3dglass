import subprocess
import shutil
import logging
from pathlib import Path
from typing import Dict, Any, Tuple
from .utils import print_info, print_success, print_warning, print_error

def check_executable(name: str, test_arg: str = "-h") -> Tuple[bool, str]:
    """
    Checks if an executable exists in system PATH and runs successfully.
    Returns (success, version_or_help_info).
    """
    path_check = shutil.which(name)
    if not path_check:
        return False, "Not found in PATH"
        
    try:
        # Run with test argument to verify it executes
        res = subprocess.run(
            [name, test_arg], 
            stdout=subprocess.PIPE, 
            stderr=subprocess.PIPE, 
            text=True, 
            timeout=5
        )
        # Extract a short summary of the stdout/stderr
        output = res.stdout if res.stdout else res.stderr
        short_info = "Available"
        if output:
            lines = [l.strip() for l in output.split('\n') if l.strip()]
            if lines:
                short_info = lines[0][:80] # Get first line, up to 80 chars
        return True, short_info
    except subprocess.TimeoutExpired:
        return True, "Available (Timeout executing test)"
    except Exception as e:
        return False, f"Found at {path_check} but failed to run: {e}"

def check_nvidia_gpu() -> Tuple[bool, str]:
    """
    Checks if an NVIDIA GPU is available via nvidia-smi.
    """
    path_check = shutil.which("nvidia-smi")
    if not path_check:
        return False, "nvidia-smi not found. CUDA acceleration might not be configured."
        
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=gpu_name,driver_version", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5
        )
        if res.returncode == 0 and res.stdout.strip():
            gpu_name = res.stdout.strip()
            return True, f"NVIDIA GPU Detected: {gpu_name}"
        return False, "nvidia-smi ran but returned no GPU info."
    except Exception as e:
        return False, f"nvidia-smi failed: {e}"

def run_all_checks(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Runs all dependency and GPU checks and returns a summary dict.
    """
    print_info("Starting System Dependency Check...")
    
    # Extract configured paths (fall back to standard names)
    paths_config = config.get("paths", {})
    ffmpeg_cmd = paths_config.get("ffmpeg", "ffmpeg")
    colmap_cmd = paths_config.get("colmap", "colmap")
    interface_colmap_cmd = paths_config.get("interface_colmap", "InterfaceCOLMAP")
    densify_cmd = paths_config.get("densify_point_cloud", "DensifyPointCloud")
    reconstruct_cmd = paths_config.get("reconstruct_mesh", "ReconstructMesh")
    refine_cmd = paths_config.get("refine_mesh", "RefineMesh")
    texture_cmd = paths_config.get("texture_mesh", "TextureMesh")
    
    results = {}
    
    # 1. Check FFmpeg
    ffmpeg_ok, ffmpeg_info = check_executable(ffmpeg_cmd, "-version")
    results["ffmpeg"] = {"ok": ffmpeg_ok, "info": ffmpeg_info, "cmd": ffmpeg_cmd}
    if ffmpeg_ok:
        print_success(f"FFmpeg is available. Info: {ffmpeg_info}")
    else:
        print_error(f"FFmpeg check FAILED using command '{ffmpeg_cmd}'.")
        
    # 2. Check COLMAP
    colmap_ok, colmap_info = check_executable(colmap_cmd, "help")
    results["colmap"] = {"ok": colmap_ok, "info": colmap_info, "cmd": colmap_cmd}
    if colmap_ok:
        print_success(f"COLMAP is available. Info: {colmap_info}")
    else:
        print_error(f"COLMAP check FAILED using command '{colmap_cmd}'.")
        
    # 3. Check OpenMVS binaries
    openmvs_bins = {
        "InterfaceCOLMAP": (interface_colmap_cmd, "-h"),
        "DensifyPointCloud": (densify_cmd, "-h"),
        "ReconstructMesh": (reconstruct_cmd, "-h"),
        "RefineMesh": (refine_cmd, "-h"),
        "TextureMesh": (texture_cmd, "-h")
    }
    
    results["openmvs"] = {}
    openmvs_ok = True
    for name, (cmd, arg) in openmvs_bins.items():
        ok, info = check_executable(cmd, arg)
        results["openmvs"][name] = {"ok": ok, "info": info, "cmd": cmd}
        if ok:
            print_success(f"OpenMVS {name} is available.")
        else:
            print_error(f"OpenMVS {name} check FAILED using command '{cmd}'.")
            openmvs_ok = False
            
    # 4. Check GPU
    gpu_ok, gpu_info = check_nvidia_gpu()
    results["gpu"] = {"ok": gpu_ok, "info": gpu_info}
    if gpu_ok:
        print_success(gpu_info)
    else:
        print_warning(gpu_info)
        
    # Final assessment
    results["all_ok"] = ffmpeg_ok and colmap_ok and openmvs_ok
    
    if results["all_ok"]:
        print_success("All core command-line dependencies are successfully resolved!")
    else:
        print_error("Some system dependencies are missing from your PATH. Check README.md for installation instructions.")
        
    return results
