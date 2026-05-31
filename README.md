# 🔮 Antigravity Photogrammetry Studio

An advanced, open-source-only local photogrammetry application designed to convert smooth $360^\circ$ orbit videos of objects (e.g. tumblers, glass targets) into highly accurate 3D models. 

This pipeline is optimized for Windows laptops with **NVIDIA RTX 4060 GPU** (leveraging CUDA SIFT feature extraction and PatchMatch stereo) and supports **sub-millimetre dimensional accuracy** when capture conditions, surface texture, and scaling calibration references are optimal.

---

## 🛠️ Preferred Open-Source Stack

1. **Python 3.10+**: Core runner and logic interface.
2. **FFmpeg**: Configurable sub-sampled frame extraction.
3. **OpenCV**: Laplacian-based frame sharpness scoring, under/overexposure filtering, and threshold masking.
4. **COLMAP**: GPU-accelerated SIFT feature extraction/matching, sparse mapping, distortion rectification, and geometric stereo depth fusion.
5. **OpenMVS**: Dense point cloud completion, Poisson surface meshing, mesh resolution refining, and UV photo-texturing.
6. **Open3D / Trimesh**: 3D math, visual point-picking scaling, and multi-format metric file exports (STL, OBJ, PLY).
7. **Streamlit**: Elegant web-based visual dashboard.

---

## 📥 Windows Manual Dependency Setup

For the application to execute, **FFmpeg**, **COLMAP**, and **OpenMVS** must be installed on your system and their respective folder paths added to your system `PATH` environment variable.

### 1. Install FFmpeg
* Download the full Windows builds from [Gyan.dev FFmpeg Builds](https://www.gyan.dev/ffmpeg/builds/).
* Extract the zip folder (e.g., to `C:\ffmpeg`).
* Add `C:\ffmpeg\bin` to your system Environment Variables **PATH**.

### 2. Install COLMAP (CUDA Enabled)
* Download the Windows release with CUDA support (e.g. `colmap-x.x-windows-cuda.zip`) from the official [COLMAP GitHub Releases](https://github.com/colmap/colmap/releases).
* Extract the folder (e.g., to `C:\colmap`).
* Add `C:\colmap` (the folder containing `colmap.exe`) to your system Environment Variables **PATH**.
* Ensure you have updated NVIDIA graphics drivers for your RTX 4060.

### 3. Install OpenMVS
* Download pre-compiled Windows binaries from the official [OpenMVS GitHub Releases](https://github.com/cdcseacave/openmvs/releases) or community-maintained builds.
* Extract the zip (e.g., to `C:\openmvs`).
* Add the folder containing `InterfaceCOLMAP.exe`, `DensifyPointCloud.exe`, `ReconstructMesh.exe`, `RefineMesh.exe`, and `TextureMesh.exe` to your system Environment Variables **PATH**.

> [!NOTE]
> **Verify System PATH**:
> Open PowerShell and run:
> ```powershell
> ffmpeg -version
> colmap help
> InterfaceCOLMAP -h
> ```
> If any command returns "not recognized", double check your PATH variable setup and restart your terminal.

---

## 🚀 Installation & Python Setup

1. Clone or open this repository workspace folder.
2. Open PowerShell inside `c:\work2\3DGlass`.
3. Create and activate a Python 3.10+ virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```
4. Install all Python package dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

---

## 💻 Command-Line Interface (CLI) Usage

The application coordinates the entire pipeline in **9 resumable stages**. You can execute the entire pipeline with a single command or run stages one by one.

### Full Reconstruction CLI Example (PowerShell Multi-line)

```powershell
python app.py `
  --video "C:\Users\saji\Downloads\APD.mp4" `
  --project-name APD `
  --fps 3 `
  --min-sharpness 120 `
  --matcher sequential `
  --use-gpu true
```

### CLI Parameters Reference
* `--video` / `-v`: Absolute path to the source MP4 video.
* `--project-name` / `-p`: Project folder name created inside `projects/` (defaults to `tumbler_reconstruction`).
* `--fps` / `-f`: Extraction frame rate (defaults to `3` FPS).
* `--min-sharpness` / `-s`: Threshold for Laplacian sharpness scoring (defaults to `100.0`).
* `--target-frames` / `-t`: Maximum uniform binned downsampling count (defaults to `200`). Highly recommended to keep between `150` and `300` for smooth orbits.
* `--matcher` / `-m`: COLMAP matcher strategy (`sequential` for circular orbits, `exhaustive` for unstructured captures).
* `--use-gpu` / `-g`: Set `true` to accelerate extraction SIFT matching using your RTX 4060 CUDA cores.
* `--stage`: Run only a specific stage: `check`, `extract`, `quality`, `mask`, `colmap`, `openmvs`, `scale`, `report`.
* `--resume`: Flag to skip successfully completed stages, starting directly from the first incomplete phase.

---

## 🖥️ Streamlit Visual Dashboard

For a premium, interactive web interface, launch the Streamlit app:

```powershell
streamlit run streamlit_app.py
```

### Streamlit Features:
1. **Interactive Workspace Hub**: Create or select projects visually.
2. **Dependency Status Panel**: Color-coded badges indicating path status for all executables.
3. **Advanced Parameters**: Sliders to tune downsampling counts and sharpness thresholds in real-time.
4. **Log Terminal Visualizer**: Mirrors stdout and stderr outputs of COLMAP and OpenMVS in real-time.
5. **Quality Explorer Plot**: Interactive Matplotlib chart showcasing frame sharpness scores with a visual threshold limit line.
6. **Deliverables Portal**: Inspect and load the final HTML report and output models natively inside the page.

---

## 📏 Physical Scale Calibration Guide

By default, photogrammetry creates models with **arbitrary scale**. To achieve millimetre dimensions:

### 1. Open3D Visual Picker Method (Interactive)
Run the calibration command on your calibrated project:
```powershell
python app.py --project-name APD --stage scale --scale-ref-mm 200.0
```
This spawns a visual 3D window displaying your dense point cloud:
* Use your mouse to rotate and zoom.
* **Hold `Shift` and `Left-Click`** on exactly two features on the model (e.g., top and bottom rim of the tumbler).
* Press **`Q`** or close the window to submit.
* The script calculates the Euclidean distance between these coordinates, computes the exact scaling ratio, and scales your model.

### 2. Headless/Manual Coordinate Method
If a GUI cannot be spawned, locate two points in **MeshLab** or **CloudCompare** and enter their exact 3D coordinates in the Streamlit **Metric Scale Calibration** tab.

### Calibrated Deliverables Created:
* `dense_cloud_scaled.ply`: Calibrated dense point cloud.
* `tumbler_textured_scaled.obj`: Calibrated textured mesh.
* `tumbler_mesh_scaled.stl`: Calibrated STL mesh (ready for CAD import and **3D Printing**!).
* `tumbler_mesh_scaled.ply`: Calibrated mesh.

---

## 🔮 Sub-Millimetre Accuracy Guidelines & Best Practices

Photogrammetry from video can achieve sub-millimetre dimensional precision, but relies heavily on capture quality and surface textures:

1. **Anti-Reflection Matte Coating**: Stainless steel, ceramic, or glass tumblers are highly reflective and lack visual features. **Spraying a temporary light, matte chalk powder or a fine speckle pattern** on the object is highly critical. Without tracking features, COLMAP matching will fail or distort.
2. **Locked Camera Settings**: Ensure exposure, manual focus, white balance, and aperture are completely locked. Auto-adjusting exposure shifts camera calibration metrics, degrading accuracy.
3. **Uniform Diffuse Lighting**: Avoid bright direct hotspots or harsh casting shadows. Uniform, soft lighting guarantees identical surface colors across all orbit angles.
4. **Fiducial Reference Base**: Place your tumbler on a high-contrast mat featuring **ArUco markers or AprilTags** alongside a physical scale bar. This speeds up matching and validates scale measurements.
5. **Orthogonal Caliper Validation**: Verify the output STL dimensions using physical digital calipers. Measure orthogonal heights and base diameters on the physical tumbler and compare them with scaled STL mesh coordinates.
