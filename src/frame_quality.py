import cv2
import shutil
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple
from tqdm import tqdm
from .utils import print_info, print_success, print_warning, print_error

class FrameQualityFilter:
    """
    Evaluates frame quality (sharpness, exposure) using OpenCV,
    and performs binned selection to ensure uniform spatial/temporal distribution.
    """
    def __init__(self, config: Dict[str, Any], project_dirs: Dict[str, Path]):
        self.config = config
        self.dirs = project_dirs
        
        # Load quality and downsampling configurations
        q_config = config.get("quality", {})
        self.min_sharpness = q_config.get("min_sharpness", 100.0)
        self.target_frames = q_config.get("target_frames", 200)
        
        self.dark_threshold = q_config.get("exposure_dark_threshold", 15)
        self.dark_limit = q_config.get("exposure_dark_limit", 0.15)
        self.bright_threshold = q_config.get("exposure_bright_threshold", 240)
        self.bright_limit = q_config.get("exposure_bright_limit", 0.15)
        
        # Get format
        extraction_config = config.get("extraction", {})
        self.img_format = extraction_config.get("img_format", "jpg").lower()

    def calculate_sharpness(self, img_path: Path) -> Tuple[float, float, float, str]:
        """
        Calculates sharpness (variance of Laplacian) and exposure.
        Returns: (sharpness_score, dark_ratio, bright_ratio, status_reason)
        """
        # Read image in grayscale
        img = cv2.imread(str(img_path))
        if img is None:
            return 0.0, 0.0, 0.0, "Invalid or unreadable image file"
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 1. Calculate variance of Laplacian as sharpness metric
        # Larger variance indicates more high-frequency edges (sharper details)
        sharpness_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # 2. Exposure check
        total_pixels = gray.size
        dark_pixels = np.sum(gray < self.dark_threshold)
        bright_pixels = np.sum(gray > self.bright_threshold)
        
        dark_ratio = float(dark_pixels / total_pixels)
        bright_ratio = float(bright_pixels / total_pixels)
        
        reason = "OK"
        if dark_ratio > self.dark_limit:
            reason = f"Underexposed (dark ratio {dark_ratio:.2f} > limit {self.dark_limit:.2f})"
        elif bright_ratio > self.bright_limit:
            reason = f"Overexposed (bright ratio {bright_ratio:.2f} > limit {self.bright_limit:.2f})"
        elif sharpness_score < self.min_sharpness:
            reason = f"Blurry (sharpness {sharpness_score:.1f} < threshold {self.min_sharpness:.1f})"
            
        return sharpness_score, dark_ratio, bright_ratio, reason

    def filter_and_downsample(self, custom_min_sharpness: float = None, custom_target_frames: int = None) -> int:
        """
        Processes raw frames, filters them, and performs binned downsampling.
        Copies the selected frames to 'frames_selected/'.
        """
        min_sharp = custom_min_sharpness if custom_min_sharpness is not None else self.min_sharpness
        target_count = custom_target_frames if custom_target_frames is not None else self.target_frames
        
        raw_dir = self.dirs["frames_raw"]
        selected_dir = self.dirs["frames_selected"]
        
        # Gather all raw frames, sorted alphabetically/temporally
        raw_files = sorted(list(raw_dir.glob(f"*.{self.img_format}")))
        num_raw = len(raw_files)
        
        if num_raw == 0:
            err_msg = f"No raw frames found in {raw_dir}. Run frame extraction first."
            print_error(err_msg)
            raise FileNotFoundError(err_msg)
            
        print_info(f"Analyzing quality of {num_raw} raw frames...")
        
        # Step 1: Analyze all frames
        results = []
        for path in tqdm(raw_files, desc="Quality Check"):
            sharpness, dark_ratio, bright_ratio, reason = self.calculate_sharpness(path)
            results.append({
                "path": path,
                "name": path.name,
                "sharpness": sharpness,
                "dark_ratio": dark_ratio,
                "bright_ratio": bright_ratio,
                "filter_reason": reason,
                "is_valid": (reason == "OK" or "Blurry" in reason) # Keep blurry in selection candidates, just flag them
            })
            
        # Step 2: Implement uniform binned selection
        # We want to divide the frame sequence into target_count bins and pick the sharpest OK frame in each bin.
        # This prevents selecting frames only from a static segment of a video.
        
        # Clear existing selections (both jpg and png to avoid format mixture)
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
            for existing in selected_dir.glob(ext):
                try:
                    existing.unlink()
                except Exception as e:
                    print_warning(f"Could not delete {existing.name}: {e}")
            
        selected_paths = set()
        selection_records = [] # For CSV reporting
        
        # Adaptive Threshold Loop to guarantee at least 15 frames are selected for meshing
        current_min_sharp = min_sharp
        for attempt in range(5):
            selected_paths.clear()
            
            # Recalculate filter reasons based on the current threshold
            for r in results:
                # Exposure is independent of sharpness
                is_exposed = not ("Underexposed" in r["filter_reason"] or "Overexposed" in r["filter_reason"])
                if is_exposed:
                    if r["sharpness"] >= current_min_sharp:
                        r["filter_reason"] = "OK"
                        r["is_valid"] = True
                    else:
                        r["filter_reason"] = f"Blurry (sharpness {r['sharpness']:.1f} < threshold {current_min_sharp:.1f})"
                        r["is_valid"] = False
            
            if num_raw <= target_count:
                # If we have fewer frames than the target count, just select all frames that are fully OK
                print_info(f"Raw frame count ({num_raw}) is less than target ({target_count}). Selecting all non-blurry, well-exposed frames at threshold {current_min_sharp:.1f}.")
                for r in results:
                    is_selected = (r["filter_reason"] == "OK")
                    r["selected"] = is_selected
                    r["selection_reason"] = "OK - All raw frames evaluated" if is_selected else r["filter_reason"]
                    if is_selected:
                        selected_paths.add(r["path"])
            else:
                # Perform binned downsampling
                print_info(f"Performing uniform downsampling from {num_raw} to target {target_count} frames at threshold {current_min_sharp:.1f}...")
                
                # Create N bins
                bins = np.array_split(np.arange(num_raw), target_count)
                
                for bin_idx, indices in enumerate(bins):
                    bin_results = [results[i] for i in indices]
                    
                    # Filter candidates in this bin that are well-exposed (valid)
                    candidates = [r for r in bin_results if r["is_valid"] and not ("Underexposed" in r["filter_reason"] or "Overexposed" in r["filter_reason"])]
                    
                    if not candidates:
                        # No well-exposed candidate in this bin, we check all of them
                        candidates = bin_results
                        
                    # From candidates, find the one with the highest sharpness
                    best_candidate = max(candidates, key=lambda x: x["sharpness"])
                    
                    # Check if it satisfies the minimum sharpness threshold
                    if best_candidate["sharpness"] >= current_min_sharp and best_candidate["filter_reason"] == "OK":
                        best_candidate["selected"] = True
                        best_candidate["selection_reason"] = f"OK - Sharpest in bin {bin_idx+1}"
                        selected_paths.add(best_candidate["path"])
                    else:
                        best_candidate["selected"] = False
                        if best_candidate["sharpness"] < current_min_sharp:
                            best_candidate["selection_reason"] = f"Rejected: Sharpest frame in bin {bin_idx+1} is below threshold ({best_candidate['sharpness']:.1f} < {current_min_sharp})"
                        else:
                            best_candidate["selection_reason"] = f"Rejected: {best_candidate['filter_reason']}"
                            
            num_selected = len(selected_paths)
            # If we met the minimum 15 frames needed for Meshing, or we hit bottom threshold, stop
            if num_selected >= 15 or current_min_sharp <= 25.0 or num_raw < 15:
                break
                
            # Otherwise, dynamically lower threshold and re-evaluate
            new_threshold = max(25.0, current_min_sharp - 10.0)
            print_warning(f"Only {num_selected} frames selected. Dynamically relaxing sharpness threshold from {current_min_sharp:.1f} to {new_threshold:.1f} to gather at least 15 frames for meshing...")
            current_min_sharp = new_threshold
            
        # Mark all other skipped frames as unselected
        for r in results:
            if r["path"] not in selected_paths:
                r["selected"] = False
                if "selection_reason" not in r:
                    r["selection_reason"] = f"Skipped (other frame chosen in bin) / {r['filter_reason']}"
                        
        # Step 3: Copy selected files & write CSV report
        print_info(f"Copying {len(selected_paths)} selected frames to {selected_dir}...")
        for r in results:
            if r["selected"]:
                shutil.copy2(r["path"], selected_dir / r["name"])
                
        # Write CSV report
        report_data = []
        for r in results:
            report_data.append({
                "frame_name": r["name"],
                "sharpness_score": round(r["sharpness"], 2),
                "dark_ratio": round(r["dark_ratio"], 3),
                "bright_ratio": round(r["bright_ratio"], 3),
                "selected": r["selected"],
                "reason": r["selection_reason"]
            })
            
        df = pd.DataFrame(report_data)
        csv_path = self.dirs["reports"] / "frame_quality_report.csv"
        df.to_csv(csv_path, index=False)
        
        num_selected = len(selected_paths)
        print_success(f"Frame quality filtering complete!")
        print_success(f"Selected {num_selected} frames out of {num_raw} raw frames.")
        print_success(f"Detailed frame quality report saved to: {csv_path}")
        
        if num_selected < 150:
            print_warning(f"Extracted frame count ({num_selected}) is less than recommended 150 frames. Sparse reconstruction might contain gaps or fail completely.")
        elif num_selected > 350:
            print_warning(f"Extracted frame count ({num_selected}) is high. This will slow down COLMAP matching. Recommended target is 150-300 frames.")
            
        return num_selected
