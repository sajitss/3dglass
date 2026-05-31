import cv2
import shutil
import numpy as np
from pathlib import Path
from typing import Dict, Any, List
from .utils import print_info, print_success, print_warning, print_error

class MaskGenerator:
    """
    Extensible module for generating image masks to exclude background noise.
    Supports basic color thresholding, manual mask loading, and provides hooks
    for Segment Anything (SAM) or rembg integrations.
    """
    def __init__(self, config: Dict[str, Any], project_dirs: Dict[str, Path]):
        self.config = config
        self.dirs = project_dirs
        
        mask_config = config.get("masking", {})
        self.enable_auto_mask = mask_config.get("enable_auto_mask", False)
        self.bg_color = mask_config.get("background_color", [255, 255, 255])
        
        extraction_config = config.get("extraction", {})
        self.img_format = extraction_config.get("img_format", "jpg").lower()

    def generate_threshold_mask(self, img_path: Path, output_mask_path: Path, tolerance: int = 40):
        """
        Generates a basic binary mask based on background color thresholding.
        Useful when scanning a matte/speckle object on a solid bright background.
        """
        img = cv2.imread(str(img_path))
        if img is None:
            return
            
        # Convert background color list to numpy array (BGR)
        bg = np.array(self.bg_color, dtype=np.uint8)
        
        # Calculate absolute difference between image pixels and background color
        diff = cv2.absdiff(img, bg)
        
        # Sum differences across color channels
        diff_sum = np.sum(diff, axis=2)
        
        # Create a mask where difference from background is greater than tolerance (foreground)
        # Foreground is 255 (white), background is 0 (black)
        mask = np.zeros_like(diff_sum, dtype=np.uint8)
        mask[diff_sum > tolerance] = 255
        
        # Clean up mask with some basic morphology (dilation/erosion to close small holes)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Save mask as PNG (must be PNG for transparency/binary support in COLMAP)
        cv2.imwrite(str(output_mask_path), mask)

    def process_masks(self) -> bool:
        """
        Processes selected frames and generates or formats masks.
        Returns True if masks are ready to be used in COLMAP, False otherwise.
        """
        selected_dir = self.dirs["frames_selected"]
        mask_dir = self.dirs["masks"]
        
        selected_images = list(selected_dir.glob(f"*.{self.img_format}"))
        if not selected_images:
            print_warning("No selected frames found. Skip masking.")
            return False
            
        # Check if masks already exist or auto mask is enabled
        existing_masks = list(mask_dir.glob("*.png"))
        
        if not self.enable_auto_mask and not existing_masks:
            print_info("Automatic masking is disabled and no manual masks were found. Proceeding without masks.")
            return False
            
        print_info("Processing image masks for COLMAP...")
        
        # COLMAP expects masks in the mask directory with the filename:
        # <image_filename>.png (e.g. frame_00001.jpg -> frame_00001.jpg.png)
        # This is the most robust way to supply masks.
        
        processed_count = 0
        for img_path in selected_images:
            target_mask_name = f"{img_path.name}.png"
            target_mask_path = mask_dir / target_mask_name
            
            # Case 1: Manual mask is placed in masks/ but might be named <frame_number>.png
            # Let's see if there's a matching mask file like frame_00001.png
            alt_mask_path = mask_dir / f"{img_path.stem}.png"
            
            if target_mask_path.exists():
                processed_count += 1
                continue
            elif alt_mask_path.exists() and not target_mask_path.exists():
                # Rename/copy it to COLMAP expected format
                shutil.copy2(alt_mask_path, target_mask_path)
                processed_count += 1
                continue
                
            # Case 2: Auto masking is enabled and no mask exists
            if self.enable_auto_mask:
                self.generate_threshold_mask(img_path, target_mask_path)
                processed_count += 1
                
        if processed_count > 0:
            print_success(f"Mask processing complete! Prepared {processed_count} masks in {mask_dir} for reconstruction.")
            return True
            
        return False
        
    def get_rembg_hook_description(self) -> str:
        """
        Helpful hook explanation for developers wishing to implement deep learning segmentation.
        """
        return (
            "Hook for rembg / Segment Anything Model (SAM):\n"
            "1. Install rembg: pip install rembg pillow\n"
            "2. Import: from rembg import remove\n"
            "3. Process: \n"
            "   with open(img_path, 'rb') as i:\n"
            "       input_data = i.read()\n"
            "       output_data = remove(input_data, only_mask=True)\n"
            "       with open(target_mask_path, 'wb') as o:\n"
            "           o.write(output_data)"
        )
