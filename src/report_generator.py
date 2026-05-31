import os
import yaml
from pathlib import Path
from typing import Dict, Any, List
from .utils import print_info, print_success, print_error

class ReportGenerator:
    """
    Generates structured photogrammetry reports in Markdown and premium HTML format.
    Aggregates runtime statistics, configuration details, output files, and accuracy diagnostics.
    """
    def __init__(self, config: Dict[str, Any], project_dirs: Dict[str, Path]):
        self.config = config
        self.dirs = project_dirs
        self.project_name = project_dirs["root"].name
        
    def get_file_size_str(self, path: Path) -> str:
        """
        Returns human-readable size string of a file.
        """
        if not path.exists():
            return "N/A"
        size = path.stat().st_size
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size < 1024.0:
                return f"{size:.2f} {unit}"
            size /= 1024.0
        return f"{size:.2f} TB"

    def compile_report(self, run_stats: Dict[str, Any]):
        """
        Compiles the pipeline statistics and generates both MD and HTML reports.
        """
        print_info("Generating reconstruction quality reports...")
        
        output_dir = self.dirs["output"]
        reports_dir = self.dirs["reports"]
        
        # Load scaling information if it exists
        scale_config_path = reports_dir / "scale_config.yaml"
        scale_data = {}
        if scale_config_path.exists():
            with open(scale_config_path, "r") as f:
                scale_data = yaml.safe_load(f)
                
        # Gather output files information
        outputs = []
        possible_outputs = [
            ("fused.ply", "COLMAP Dense Point Cloud"),
            ("dense_cloud.ply", "OpenMVS Dense Point Cloud"),
            ("dense_cloud_scaled.ply", "Scaled Dense Point Cloud (Metric)"),
            ("reconstructed_mesh.ply", "OpenMVS Initial Poisson Mesh"),
            ("refined_mesh.ply", "OpenMVS High-Detail Refined Mesh"),
            ("tumbler_textured.obj", "OpenMVS Textured Mesh (OBJ)"),
            ("tumbler_textured.mtl", "OpenMVS Textured Material Sheet"),
            ("tumbler_textured.png", "OpenMVS Texture Atlas Map"),
            ("tumbler_textured_scaled.obj", "Scaled Textured Mesh (Metric OBJ)"),
            ("tumbler_mesh_scaled.stl", "Scaled Metric STL Mesh (for CAD / 3D Printing)"),
            ("tumbler_mesh_scaled.ply", "Scaled Metric PLY Mesh")
        ]
        
        for filename, desc in possible_outputs:
            path = output_dir / filename
            if path.exists():
                outputs.append({
                    "name": filename,
                    "desc": desc,
                    "size": self.get_file_size_str(path)
                })
                
        # Prepare GPU name
        gpu_detected = run_stats.get("gpu_info", "NVIDIA GPU Not Configured")
        
        # Build Markdown content
        md_lines = []
        md_lines.append(f"# Photogrammetry Reconstruction Report: {self.project_name}")
        md_lines.append(f"\nThis report summarizes the photogrammetry pipeline execution, quality parameters, and final output deliverables.")
        
        md_lines.append("\n## 1. Project Specifications")
        md_lines.append(f"- **Project Name**: {self.project_name}")
        md_lines.append(f"- **Source Video File**: {run_stats.get('video_name', 'N/A')}")
        md_lines.append(f"- **Extract Frame Rate**: {run_stats.get('fps', 'N/A')} FPS")
        md_lines.append(f"- **Total Raw Frames Extracted**: {run_stats.get('raw_frames_count', 0)}")
        md_lines.append(f"- **Total Selected Frames**: {run_stats.get('selected_frames_count', 0)}")
        md_lines.append(f"- **Laplacian Blur Threshold**: {self.config.get('quality', {}).get('min_sharpness', 100.0)}")
        md_lines.append(f"- **Target Binned Downsampling Count**: {self.config.get('quality', {}).get('target_frames', 200)}")
        
        md_lines.append("\n## 2. Hardware & Pipeline Settings")
        md_lines.append(f"- **NVIDIA GPU Acceleration**: {'ENABLED (CUDA SIFT + PatchMatch)' if self.config.get('colmap', {}).get('use_gpu', True) else 'DISABLED (CPU Only)'}")
        md_lines.append(f"- **GPU Model**: {gpu_detected}")
        md_lines.append(f"- **COLMAP SIFT Feature Matcher**: {self.config.get('colmap', {}).get('matcher', 'sequential')}")
        md_lines.append(f"- **COLMAP Camera Model**: {self.config.get('colmap', {}).get('camera_model', 'OPENCV')}")
        md_lines.append(f"- **OpenMVS Resolution Level**: {self.config.get('openmvs', {}).get('resolution_level', 1)} (half size)")
        
        if scale_data:
            md_lines.append("\n## 3. Scale Calibration Details")
            md_lines.append(f"- **Calibration Status**: Metric Scaling Applied")
            md_lines.append(f"- **Target Physical Reference Distance**: {scale_data.get('real_distance_mm', 0):.2f} mm")
            md_lines.append(f"- **Arbitrary Model Distance**: {scale_data.get('arbitrary_distance', 0):.6f} units")
            md_lines.append(f"- **Applied Uniform Scale Factor**: `{scale_data.get('scale_factor', 0.0):.6e}`")
        else:
            md_lines.append("\n## 3. Scale Calibration Details")
            md_lines.append(f"- **Calibration Status**: Arbitrary Scale (Not Calibrated). Standard metric units are missing.")
            
        md_lines.append("\n## 4. Deliverables Summary")
        md_lines.append("| Output Filename | Description | File Size |")
        md_lines.append("| --- | --- | --- |")
        for out in outputs:
            md_lines.append(f"| `{out['name']}` | {out['desc']} | {out['size']} |")
            
        md_lines.append("\n## 5. Sub-Millimetre Accuracy Cautions & Guidelines")
        md_lines.append("> [!IMPORTANT]")
        md_lines.append("> To achieve maximum dimensional accuracy close to sub-millimetre standards, please review these essential photogrammetry guidelines:")
        md_lines.append("> ")
        md_lines.append("> 1. **Speckle Pattern & Matte Coating**: Shiny or transparent surfaces (like glass or stainless steel tumblers) do not hold fixed visual features. Spraying a light chalk/matte speckle pattern onto reflective surfaces is critical to avoid feature tracking failure.")
        md_lines.append("> 2. **Locked Focus & Exposure**: Keep focus, white balance, and exposure locked throughout the video orbit. Automatic exposure shifts cause feature tracking discrepancies.")
        md_lines.append("> 3. **Physical Caliper Validation**: A metric scale config was applied using a known boundary. Validate the precision using physical digital caliper measurements across orthogonal diameters (top rim, base).")
        md_lines.append("> 4. **Rigid Scale Reference**: For robust scaling, place a high-contrast metric scale bar, ArUco grid, or AprilTags immediately adjacent to the object base.")
        
        md_content = "\n".join(md_lines)
        
        # Write Markdown Report
        md_path = reports_dir / "reconstruction_report.md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_content)
            
        # Build premium HTML content
        html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>3D Photogrammetry Report - {self.project_name}</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 900px;
            margin: 0 auto;
            padding: 40px 20px;
            background-color: #f7f9fc;
        }}
        .container {{
            background: #ffffff;
            padding: 40px;
            border-radius: 12px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.05);
        }}
        h1 {{
            color: #1a365d;
            border-bottom: 2px solid #e2e8f0;
            padding-bottom: 15px;
            margin-top: 0;
            font-weight: 700;
        }}
        h2 {{
            color: #2b6cb0;
            margin-top: 30px;
            border-bottom: 1px solid #edf2f7;
            padding-bottom: 8px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px 15px;
            text-align: left;
            border-bottom: 1px solid #e2e8f0;
        }}
        th {{
            background-color: #ebf8ff;
            color: #2b6cb0;
            font-weight: 600;
        }}
        tr:hover {{
            background-color: #f8fafc;
        }}
        .badge {{
            display: inline-block;
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 0.85em;
            font-weight: 600;
            background-color: #48bb78;
            color: white;
        }}
        .badge-warning {{
            background-color: #ed8936;
        }}
        .alert {{
            background-color: #fffaf0;
            border-left: 4px solid #dd6b20;
            padding: 20px;
            border-radius: 4px;
            margin: 20px 0;
        }}
        .alert-title {{
            font-weight: bold;
            color: #dd6b20;
            margin-bottom: 8px;
        }}
        .code {{
            font-family: Consolas, monospace;
            background: #edf2f7;
            padding: 2px 6px;
            border-radius: 4px;
        }}
        .footer {{
            margin-top: 50px;
            text-align: center;
            font-size: 0.85em;
            color: #718096;
            border-top: 1px solid #e2e8f0;
            padding-top: 20px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>3D Reconstruction & Calibration Report</h1>
        <p><strong>Project:</strong> {self.project_name} | <strong>Status:</strong> <span class="badge">Success</span></p>
        
        <h2>1. Reconstruction Statistics</h2>
        <table>
            <tr><th>Metric</th><th>Value</th></tr>
            <tr><td>Source Video Name</td><td>{run_stats.get('video_name', 'N/A')}</td></tr>
            <tr><td>Extraction FPS</td><td>{run_stats.get('fps', 'N/A')}</td></tr>
            <tr><td>Raw Frames Extracted</td><td>{run_stats.get('raw_frames_count', 0)}</td></tr>
            <tr><td>Selected Frames for Reconstruction</td><td>{run_stats.get('selected_frames_count', 0)}</td></tr>
            <tr><td>Blur Threshold (Laplacian Var)</td><td>{self.config.get('quality', {}).get('min_sharpness', 100.0)}</td></tr>
        </table>
        
        <h2>2. Pipeline Configuration</h2>
        <table>
            <tr><th>Module</th><th>Setting</th></tr>
            <tr><td>GPU Acceleration (CUDA)</td><td>{'Enabled' if self.config.get('colmap', {}).get('use_gpu', True) else 'Disabled'}</td></tr>
            <tr><td>Detected GPU Hardware</td><td>{gpu_detected}</td></tr>
            <tr><td>COLMAP Matcher</td><td>{self.config.get('colmap', {}).get('matcher', 'sequential')} matcher</td></tr>
            <tr><td>OpenMVS Mesh Resolution</td><td>{self.config.get('openmvs', {}).get('resolution_level', 1)} (half size)</td></tr>
        </table>
        
        <h2>3. Scale & Dimensional Calibration</h2>
        {"<table><tr><th>Metric</th><th>Value</th></tr><tr><td>Calibration Status</td><td><span class='badge'>Calibrated</span></td></tr><tr><td>Target Calibration Reference Distance</td><td>" + f"{scale_data.get('real_distance_mm', 0):.2f} mm" + "</td></tr><tr><td>Arbitrary Coordinate Distance</td><td>" + f"{scale_data.get('arbitrary_distance', 0):.6f} units" + "</td></tr><tr><td>Applied Scale Factor</td><td><span class='code'>" + f"{scale_data.get('scale_factor', 0.0):.6e}" + "</span></td></tr></table>" if scale_data else "<div class='alert'><div class='alert-title'>Scale Not Calibrated</div>This model has arbitrary dimensions. You must apply scale calibration inside the application to enable millimetre measurements and export scaled STL meshes.</div>"}
        
        <h2>4. Generated Deliverables</h2>
        <table>
            <thead>
                <tr>
                    <th>Filename</th>
                    <th>Type</th>
                    <th>Size</th>
                </tr>
            </thead>
            <tbody>
        """
        
        for out in outputs:
            html_content += f"""
                <tr>
                    <td><span class="code">{out['name']}</span></td>
                    <td>{out['desc']}</td>
                    <td>{out['size']}</td>
                </tr>
            """
            
        html_content += f"""
            </tbody>
        </table>
        
        <div class="alert">
            <div class="alert-title">Sub-Millimetre Accuracy & Quality Cautions</div>
            <ol>
                <li><strong>Shiny Surfaces:</strong> Smooth metallic/glass surfaces do not provide static features. Spray a matte speckle coating on shiny tumblers for best tracking results.</li>
                <li><strong>Locked Focus:</strong> Do not use auto-focus, auto-white balance, or auto-exposure while orbiting. Always lock them.</li>
                <li><strong>Caliper Calibration:</strong> Validate physical dimensions across orthogonal axis using manual calipers. Adjust physical scale markers if needed.</li>
                <li><strong>Known Targets:</strong> Print and place ArUco grid markers in the background or base to improve camera registry and validate scaling coordinates.</li>
            </ol>
        </div>
        
        <div class="footer">
            Generated by Antigravity Photogrammetry Engine &copy; 2026. All rights reserved.
        </div>
    </div>
</body>
</html>
        """
        
        # Write HTML Report
        html_path = reports_dir / "reconstruction_report.html"
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_content)
            
        print_success(f"Markdown report saved: {md_path}")
        print_success(f"Premium HTML report saved: {html_path}")
