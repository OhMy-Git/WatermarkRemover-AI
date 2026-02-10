<p align="center">
  English | <a href="README.zh-TW.md">中文</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue" />
  <img src="https://img.shields.io/badge/PyTorch-supported-red" />
  <img src="https://img.shields.io/badge/CUDA-supported-green" />
  <img src="https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-lightgrey" />
  <img src="https://img.shields.io/badge/Video-NVENC-orange" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Model-YOLO%20%7C%20Florence--2%20%7C%20LaMa-purple" />
  <img src="https://img.shields.io/badge/WebUI-Gradio-yellow" />
  <img src="https://img.shields.io/badge/License-MIT-blue.svg" />
</p>

# Watermark Remover AI with Tiling and Rotation Detection

An AI-powered tool for automatically detecting and removing watermarks from images and videos.  
This project uses **YOLO** or **Florence-2** for watermark detection and supports **tiling-based scanning** and **rotation-aware detection**, generates mask files from detected bounding boxes, and then applies the **LaMa** model for high-quality image inpainting.  
All detection and removal parameters can be manually adjusted for fine-grained control.

---

## ✨ Key Features

- **Multi-media Support**  
  Supports both images (`.png`, `.jpg`, etc.) and videos (`.mp4`, `.mov`, etc.).

- **Dual Detection Engines**
  - **YOLO**  
    Fast and efficient, suitable for detecting fixed-style or well-defined watermarks.
  - **Florence-2**  
    More flexible and prompt-driven; users can guide detection using text prompts (e.g., _"white logo"_).

- **High-Quality Inpainting**  
  Uses the **LaMa** model to reconstruct removed watermark regions with natural-looking results.

- **Two Operation Modes**
  - **WebUI**  
    A user-friendly graphical interface with detailed parameter explanations, suitable for most users.
  - **Command Line Interface (CLI)**  
    Full-featured CLI via `main.py`, ideal for automation and integration.

- **Performance Optimizations**
  - **Batch Processing**  
    Batch-based detection and inpainting significantly improve video processing speed.
  - **GPU Acceleration**  
    Full NVIDIA GPU (CUDA) support, including **NVENC** hardware acceleration for video encoding.
  - **Half-Precision Inference (FP16)**  
    Reduces VRAM usage and improves speed on compatible GPUs.

- **Enhanced Detection Mechanisms**
  - **Tiling & Rotation Detection**  
    When using Florence-2, the image is divided into multiple regions and tested with rotated bounding boxes to better detect scattered or tilted watermarks.

---

## 🚀 Installation & Setup

### 1. Requirements

- Python 3.10+
- `pip` (Python package manager)
- **FFmpeg**  
  Required for video and audio processing. Ensure FFmpeg is installed and added to your system `PATH`. Download it from [Here](https://www.ffmpeg.org/download.html)
- **NVIDIA GPU (Recommended)**  
  For optimal performance, an NVIDIA GPU with the appropriate [**CUDA Toolkit**](https://developer.nvidia.com/cuda-toolkit) and [**drivers**](https://www.nvidia.com/drivers/) is strongly recommended.

---

### 2. Installation Steps

1. **Clone the Repository**

   ```bash
   git clone https://github.com/OhMy-Git/WatermarkRemover-AI.git
   cd WatermarkRemover-AI
   ```

2. **Install Python Dependencies**:
   All required dependencies are listed in requirements.txt:

   ```bash
   pip install -r requirements.txt
   ```

3. **Download Model Files**:
   This project requires three pre-trained models. Please download them manually and place them in the correct directories:
   - **YOLO Model** (Detection):
     - Download watermark-related YOLO models from [Here](https://huggingface.co/Ultralytics/YOLOv8/tree/main). Rename the file to `yolo.pt`
     - Alternatively, you may use your own trained YOLO model（must be named `yolo.pt`）
     - Final path:`models/yolo.pt`

   - **LaMa Model** (Inpainting):
     - Download `big-lama.pt` from: [Here](https://huggingface.co/fashn-ai/LaMa/resolve/main/big-lama.pt)
     - Place it under: `models/`
     - Final path:`models/big-lama.pt`

   _Note：The Florence-2 model will be automatically downloaded by the `transformers` library on first use. Please ensure you have an active internet connection._

---

## 🕹️ Usage

You can use this tool in two different ways:

### 1. WebUI (Recommended)

The easiest and most intuitive way to use the tool. From the project root directory:

```bash
python webui.py
```

A local web service will start (usually at `http://127.0.0.1:7860`).
Open this address in your browser to access the UI. All parameters are explained in clear, user-friendly language.

### 2. Command Line Interface (`main.py`)

For advanced users or automation scenarios.

**Basic usage:**

```bash
python main.py --input <input_file_or_directory> --output <output_directory> [options]
```

### 3. YOLO Detection Only

```bash
python yolo_debugger.py <input_file> <output_directory> --model <yolo_model_path>
```

### 4. Main CLI Parameters:

| Parameter                                  | Default        | Description                                       |
| :----------------------------------------- | :------------- | :------------------------------------------------ |
| `--resize-limit`                           | `768`          | Maximum image size before inpainting.             |
| `--input`                                  | `input`        | Input file or directory path.                     |
| `--output`                                 | `output`       | Output directory path.                            |
| `--model`                                  | `yolo`         | Detection model: `yolo` or `florence`             |
| `--device`                                 | `cuda` / `cpu` | Execution device (auto-detected by default).      |
| `--half-precision` / `--no-half-precision` | Enabled        | Enable FP16 inference.                            |
| `--expand`                                 | `5`            | Pixel expansion around detected bounding boxes.   |
| `--max-bbox-percent`                       | `10`           | Maximum allowed area percentage per bounding box. |
| `--lama-scale`                             | `0.5`          | Resolution scale factor for LaMa inpainting.      |
| `--video-batch-size`                       | `8`            | Batch size for video processing.                  |
| `--use-first-frame-detection`              | Disabled       | Enable first-frame detection for videos.          |

**YOLO-Specific Parameters:**

| Parameter          | Default          | Description                          |
| :----------------- | :--------------- | :----------------------------------- |
| `--yolo-model`     | `models/yolo.pt` | Path to YOLO model.                  |
| `--yolo-imgsz`     | `640`            | Input image size for YOLO inference. |
| `--conf-threshold` | `0.6`            | Detection confidence threshold.      |
| `--iou-threshold`  | `0.45`           | IOU threshold.                       |

**Florence-2專用參數:**

| Parameter          | Default                          | Description                                                    |
| :----------------- | :------------------------------- | :------------------------------------------------------------- |
| `--model-size`     | `large`                          | Model size: `base` or `large`                                  |
| `--watermark-text` | `"white English text watermark"` | Prompt used to guide watermark detection.                      |
| `--tiles-per-axis` | `5`                              | Number of tiles per axis (total tiles = square of this value). |
| `--overlap-ratio`  | `0.15`                           | Overlap ratio between tiles.                                   |

---

📸**Examples:**

![Image Example](example_img.jpg)

![Video Example](example_vid.jpg)

---

## ⚡ Performance Tips

- **Use a GPU**：This is the most important factor for performance. CPU-only mode is supported but very slow.
- **First-Frame Detection**：For videos with fixed watermark positions, enable Use First Frame Mask for Videos in WebUI or use `--use-first-frame-detection`in CLI. This provides the largest performance boost.
- **Adjust Video Batch Size (`Video Batch Size`)**：Increase batch size to improve GPU utilization if VRAM allows. Reduce it if you encounter OOM errors.
- **Reduce YOLO Image Size (`YOLO Image Size`)**：Lowering the YOLO input size (e.g., from 1280 to 640) significantly improves speed but may reduce small watermark detection accuracy.

---

## 📁 Project Structure

```
WatermarkRemover-AI/
├── main.py                    # Main CLI entry point
├── webui.py                   # Web-based UI
├── yolo_debugger.py           # YOLO watermark detection utility
├── requirements.txt           # Python dependencies
├── models/                    # Model files
│   ├── yolo.pt                # YOLO detection model (manual download)
│   └── big-lama.pt            # LaMa inpainting model
├── input/                     # Input files
├── output/                    # Output results
├── output_webui/              # WebUI outputs


## 🛠 Development Tools

- Python 3.10+
- PEP 8 coding style
- `loguru` for logging
- `click` for CLI argument parsing
- PyTorch for deep learning inference

## 🧠 Technology Stack

- Deep Learning：PyTorch
- Computer Vision：OpenCV
- Web UI：Gradio（WebUI）
- Models：
  - ultralytics（YOLO）
  - transformers（Florence-2）
  - LaMa（for inpainting）
- Utilities：numpy, PIL, tqdm, loguru


```

## ❓ FAQ

1. **Missing model files**：Ensure all required models are downloaded and placed in the correct `models/` directory.
2. **CUDA not available**：Verify your NVIDIA driver and CUDA Toolkit installation.You can check availability with:torch.cuda.is_available()
3. **FFmpeg errors**：Make sure FFmpeg is installed and accessible via system `PATH`
4. **Out of VRAM (GPU memory)**：Reduce batch size or disable half-precision inference.

---

## 💡 Recommendations

1. For remaining artifacts after automatic removal, consider manual post-processing tools such as Lama Cleaner or IOPaint Project.
2. If watermarks are rotated, modify the `angles` parameter in `main.py` (default: angles = [0, 45, 90]).
3. For videos with fixed watermark positions:
   Extract the first frame as an image.
   Tune detection parameters in image mode until the mask is correct.
   Apply the same parameters when processing the full video.
4. Track the development of the Yolo models.

The project is inspired by MrFant/WatermarkRemover-AI.
