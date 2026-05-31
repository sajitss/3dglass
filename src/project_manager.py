import shutil
import logging
from pathlib import Path
from typing import Dict, Optional, Union
from .utils import print_info, print_success, print_error

class ProjectManager:
    """
    Manages the structured folders for each photogrammetry project.
    Self-contains all inputs, intermediate files, reconstructions, outputs, logs, and reports.
    """
    def __init__(self, base_dir: Path, project_name: str):
        self.base_dir = Path(base_dir).resolve()
        self.project_name = project_name
        self.project_dir = self.base_dir / "projects" / project_name
        
        # Standard subfolder mapping
        self.dirs: Dict[str, Path] = {
            "root": self.project_dir,
            "input": self.project_dir / "input",
            "frames_raw": self.project_dir / "frames_raw",
            "frames_selected": self.project_dir / "frames_selected",
            "masks": self.project_dir / "masks",
            "colmap": self.project_dir / "colmap",
            "colmap_sparse": self.project_dir / "colmap" / "sparse",
            "colmap_dense": self.project_dir / "colmap" / "dense",
            "openmvs": self.project_dir / "openmvs",
            "output": self.project_dir / "output",
            "logs": self.project_dir / "logs",
            "reports": self.project_dir / "reports"
        }
        
    def create_project_structure(self, video_path: Optional[Union[str, Path]] = None) -> Dict[str, Path]:
        """
        Creates all directories and copies the source video to the input folder if provided.
        """
        print_info(f"Initializing project workspace for '{self.project_name}'...")
        
        # Create all folders
        for name, path in self.dirs.items():
            path.mkdir(parents=True, exist_ok=True)
            
        print_success(f"Workspace directory structure successfully created at: {self.project_dir}")
        
        # Copy video if provided
        if video_path:
            video_path = Path(video_path).resolve()
            if not video_path.exists():
                err_msg = f"Source video file not found at: {video_path}"
                print_error(err_msg)
                raise FileNotFoundError(err_msg)
                
            dest_video_path = self.dirs["input"] / video_path.name
            
            # Check if video already exists in project input directory
            if dest_video_path.exists():
                print_info(f"Video file already exists in project: {dest_video_path.name}. Skipping copy.")
            else:
                print_info(f"Copying video file to project input directory: {video_path.name}...")
                try:
                    shutil.copy2(video_path, dest_video_path)
                    print_success(f"Video copied successfully to {dest_video_path}")
                except Exception as e:
                    err_msg = f"Failed to copy video file: {e}"
                    print_error(err_msg)
                    raise RuntimeError(err_msg) from e
                    
            self.dirs["video"] = dest_video_path
        else:
            # Check if a video already exists in the input directory
            existing_videos = list(self.dirs["input"].glob("*.*"))
            if existing_videos:
                self.dirs["video"] = existing_videos[0]
                print_info(f"Found existing video in project workspace: {existing_videos[0].name}")
            else:
                self.dirs["video"] = None
                
        return self.dirs
        
    def get_log_file(self, stage_name: str) -> Path:
        """
        Returns a Path to a log file for a specific reconstruction stage.
        """
        return self.dirs["logs"] / f"{stage_name}.log"
        
    def cleanup_raw_frames(self):
        """
        Optional helper to delete raw frames to save space once a project is complete.
        """
        raw_dir = self.dirs["frames_raw"]
        if raw_dir.exists():
            print_info(f"Cleaning up raw frames in {raw_dir}...")
            shutil.rmtree(raw_dir)
            raw_dir.mkdir(exist_ok=True)
            print_success("Raw frames cleanup complete.")
