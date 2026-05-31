import os
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from .utils import print_info, print_success, print_error, run_command

class VideoFrameExtractor:
    """
    Handles frame extraction from video files using FFmpeg.
    """
    def __init__(self, config: Dict[str, Any], project_dirs: Dict[str, Path]):
        self.config = config
        self.dirs = project_dirs
        
        # Configure FFmpeg command and properties
        paths_config = config.get("paths", {})
        self.ffmpeg_cmd = paths_config.get("ffmpeg", "ffmpeg")
        
        extraction_config = config.get("extraction", {})
        self.default_fps = extraction_config.get("default_fps", 3)
        self.img_format = extraction_config.get("img_format", "jpg").lower()
        self.jpeg_quality = extraction_config.get("jpeg_quality", 2)
        
    def extract_frames(self, fps: Optional[float] = None, force: bool = False) -> int:
        """
        Runs FFmpeg to extract video frames. Returns the number of frames extracted.
        """
        video_path = self.dirs.get("video")
        if not video_path or not video_path.exists():
            err_msg = "No input video file found in the project. Cannot extract frames."
            print_error(err_msg)
            raise FileNotFoundError(err_msg)
            
        fps_rate = fps if fps is not None else self.default_fps
        raw_frames_dir = self.dirs["frames_raw"]
        
        # Check if frames already exist in raw_frames_dir
        existing_frames = list(raw_frames_dir.glob(f"*.{self.img_format}"))
        if existing_frames and not force:
            print_info(f"Raw frames directory already contains {len(existing_frames)} frames. Skipping extraction.")
            return len(existing_frames)
            
        # If force, clear the directory first so we don't mix old and new frames of any format
        if force:
            print_info("Clearing all existing raw frames to extract with new settings...")
            for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
                for f in raw_frames_dir.glob(ext):
                    try:
                        f.unlink()
                    except Exception as e:
                        print_warning(f"Could not delete {f.name}: {e}")
            
        print_info(f"Extracting frames from video '{video_path.name}' at {fps_rate} FPS...")
        
        # Format the output frame pattern
        frame_pattern = raw_frames_dir / f"frame_%05d.{self.img_format}"
        
        # Build FFmpeg command
        # -y: overwrite output files without asking
        # -i: input file
        # -vf: video filter graph (fps filter)
        cmd = [
            self.ffmpeg_cmd,
            "-y",
            "-i", str(video_path),
            "-vf", f"fps={fps_rate}"
        ]
        
        # If format is jpg, add quality flag (lower qscale is higher quality)
        if self.img_format == "jpg" or self.img_format == "jpeg":
            cmd.extend(["-qscale:v", str(self.jpeg_quality)])
            
        cmd.append(str(frame_pattern))
        
        log_file = self.dirs["logs"] / "frame_extraction.log"
        
        try:
            run_command(cmd, log_file=log_file)
        except Exception as e:
            err_msg = f"FFmpeg execution failed: {e}. Check log at {log_file}."
            print_error(err_msg)
            raise RuntimeError(err_msg) from e
            
        # Count extracted frames
        extracted_frames = list(raw_frames_dir.glob(f"*.{self.img_format}"))
        num_frames = len(extracted_frames)
        
        if num_frames == 0:
            err_msg = "FFmpeg completed but zero frames were extracted. Check video codec compatibility."
            print_error(err_msg)
            raise RuntimeError(err_msg)
            
        print_success(f"Frame extraction complete! Successfully extracted {num_frames} frames to {raw_frames_dir}")
        return num_frames
