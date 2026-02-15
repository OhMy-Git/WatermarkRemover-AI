import gradio as gr
from pathlib import Path
import subprocess
import os
import sys

def process_media(model, input_file, conf_threshold, iou_threshold, single_detection, yolo_imgsz, model_size, watermark_text, use_first_frame_mask, video_batch_size, resize_limit, expand, max_bbox_percent, half_precision, lama_scale, tiles_per_axis, overlap_ratio, rotate_angle_step):
    if input_file is None:
        yield None, "Please upload a file. 請上傳要去除浮水印的圖像或影片。"
        return

    input_path = Path(input_file)
    output_dir = Path("output_webui")
    output_dir.mkdir(parents=True, exist_ok=True)
    # main.py會新增 _no_watermark 後綴，因此這裡需要考慮這一點
    output_filename = input_path.stem + "_no_watermark" + input_path.suffix
    output_path = output_dir / output_filename

    cmd = [
        sys.executable, "-u", "main.py",  # 使用 -u 以獲得無緩衝輸出
        "--input", str(input_path),
        "--output", str(output_dir),
        "--model", model,
        "--resize-limit", str(resize_limit),
        "--expand", str(expand),
        "--max-bbox-percent", str(max_bbox_percent),
        "--lama-scale", str(lama_scale),
        "--rotate-angle-step", str(rotate_angle_step),
    ]

    if half_precision:
        cmd.append("--half-precision")
    else:
        cmd.append("--no-half-precision")

    if model == 'yolo':
        cmd.extend([
            "--conf-threshold", str(conf_threshold),
            "--iou-threshold", str(iou_threshold),
            "--yolo-imgsz", str(yolo_imgsz),
        ])
        if single_detection:
            cmd.append("--single-detection")
    else:  # florence
            cmd.extend([
                "--model-size", model_size,
                "--watermark-text", watermark_text,
                "--tiles-per-axis", str(tiles_per_axis),
                "--overlap-ratio", str(overlap_ratio), # <-- 將數值傳給 main.py
                "--rotate-angle-step", str(rotate_angle_step)
            ])

    if input_path.suffix.lower() in {'.mp4', '.avi', '.mov', '.mkv'}:
        cmd.extend(["--video-batch-size", str(video_batch_size)])
        if use_first_frame_mask:
            cmd.append("--use-first-frame-detection")

    print(f"Running command: {' '.join(cmd)}")

    # 建立環境變數，強制 Python 子程序使用 UTF-8
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    # 使用 Popen 進行即時串流輸出
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding='utf-8',   # 強制使用 utf-8 解碼
        errors='replace',    # 如果遇到無法解析的字元，替換掉而不拋出錯誤
        bufsize=1,
        env=env              # 傳入環境變數
    )

    log_output = ""
    # 修正：使用更穩定的方式讀取即時日誌
    while True:
        # 檢查 stdout 是否為 None，避免 Pylance 警告
        if process.stdout is None:
            break
            
        try:
            line = process.stdout.readline()
            if not line and process.poll() is not None:
                break
            
            if line:
                # 即時輸出到主控台
                print(line.strip())
                # 更新並回傳給 Gradio UI
                log_output += line
                yield None, log_output
        except Exception as e:
            # 如果讀取過程中出現錯誤，特別是連線重置錯誤，則跳出循環
            error_str = str(e)
            if "ConnectionResetError" in error_str or "WinError 10054" in error_str or "OSError" in error_str:
                # 這通常是程序正常結束時的正常現象，不應該被視為錯誤
                break
            print(f"Error reading from process stdout: {e}")
            break

    # 修正：更安全地等待程序結束並處理可能的異常
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        # 修正：更安全地等待程序結束並處理可能的異常
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        except Exception as e:
            # 忽略與程序結束相關的異常，特別是連線重置錯誤
            error_str = str(e)
            if "ConnectionResetError" in error_str or "WinError 10054" in error_str or "OSError" in error_str:
                # 忽略連線重置錯誤，這通常發生在程序正常結束時
                pass
            else:
                # 如果不是連線重置錯誤，則重新拋出異常
                raise e
    except Exception as e:
        # 忽略與程序結束相關的異常，特別是連線重置錯誤
        error_str = str(e)
        if "ConnectionResetError" in error_str or "WinError 10054" in error_str:
            # 忽略連線重置錯誤，這通常發生在程序正常結束時
            pass
        elif "OSError" in error_str and "10054" in error_str:
            # Windows 特定的連線重置錯誤
            pass
        else:
            # 如果不是連線重置錯誤，則重新拋出異常
            raise e
    
    if process.returncode == 0:
        final_status = f"✅ Processing complete.\nOutput saved to {output_path}\n\n--- Full Log ---\n{log_output}"
        # 確保路徑格式正確，Gradio 需要完整的路徑格式
        abs_output_path = str(output_path.absolute())
        yield abs_output_path, final_status
    else:
        final_status = f"❌ An error occurred.\n\n--- Error Log ---\n{log_output}"
        yield None, final_status

with gr.Blocks() as demo:
    gr.Markdown("# Watermark Remover AI with Tiling and Rotation Detection - 支援切片與旋轉偵測的 AI 浮水印移除工具")
    gr.Markdown("Upload an image or video to remove the watermark. 請上傳要移除浮水印的圖片或影片。")

    model_selector = gr.Radio(
        ["yolo", "florence"],
        value="yolo",
        label="Detection Model",
        info="選擇用來偵測浮水印的模型。YOLO 通常更快，Florence-2 則更具彈性。"
    )

    with gr.Tabs():
        with gr.TabItem("Image"):
            with gr.Row():
                image_input = gr.Image(
                    type="filepath",
                    label="Input Image",
                    height=300,
                    width=400,
                    interactive=True,
                    show_label=True,
                    scale=1
                )
                # 設定輸出圖片類型為 filepath，調整大小並支援互動
                image_output = gr.Image(
                    type="filepath",
                    label="Output Image",
                    height=300,
                    width=400,
                    interactive=False,
                    show_label=True,
                    scale=1
                )
            image_status = gr.Textbox(label="Status", lines=10)
            process_image_button = gr.Button("Remove Watermark from Image")

        with gr.TabItem("Video"):
            with gr.Row():
                video_input = gr.Video(
                    label="Input Video",
                    height=300,
                    width=400,
                    interactive=True,
                    scale=1
                )
                video_output = gr.Video(
                    label="Output Video",
                    height=300,
                    width=400,
                    interactive=False,
                    scale=1
                )
            video_status = gr.Textbox(label="Status", lines=10)
            process_video_button = gr.Button("Remove Watermark from Video")

    with gr.Accordion("General Processing Options", open=True):
        resize_limit = gr.Slider(
            minimum=256,
            maximum=2048,
            value=768,
            step=64,
            label="Resize Limit",
            info="影像在送入修復模型前的最大尺寸。較小的值可以節省顯存，但可能降低修復品質。"
        )
        expand = gr.Slider(
            minimum=0,
            maximum=50,
            value=5,
            step=1,
            label="Expand Pixels",
            info="浮水印偵測框向外擴展的像素數量。適當增加可確保浮水印被完全覆蓋，但過大會影響周圍內容。"
        )
        max_bbox_percent = gr.Slider(
            minimum=1.0,
            maximum=50.0,
            value=10.0,
            label="Max Bbox Percent",
            info="單個浮水印偵測框佔影像總面積的最大百分比。超過此比例的框將被忽略，以避免誤刪非浮水印區域。"
        )
        half_precision = gr.Checkbox(
            label="Use Half Precision (FP16)",
            value=True,
            info="啟用半精度浮點運算（FP16），可減少顯存使用並加速推論，但可能對精度有輕微影響。"
        )
        lama_scale = gr.Slider(
            minimum=0.1,
            maximum=1.0,
            value=0.5,
            step=0.1,
            label="LaMa Scale Factor",
            info="LaMa 處理解析度的縮放因子，值越小速度越快，品質越低。"
        )

    with gr.Accordion("Model Specific Options", open=True):
        with gr.Column(visible=True) as yolo_options:
            conf_threshold = gr.Slider(
                minimum=0.1,
                maximum=1.0,
                value=0.6,
                label="YOLO Confidence Threshold",
                info="YOLO 模型偵測浮水印的信心閾值。值越高，偵測結果越可靠，但可能漏掉不明顯的浮水印。"
            )
            iou_threshold = gr.Slider(
                minimum=0.1,
                maximum=1.0,
                value=0.45,
                label="YOLO IOU Threshold",
                info="YOLO 模型在非極大值抑制（NMS）中，用於合併重疊偵測框的交併比閾值。值越高，合併越嚴格。"
            )
            single_detection = gr.Checkbox(
                label="YOLO Single Detection",
                value=True,
                info="YOLO 模式下，是否只保留信心值最高的單一偵測框。適用於圖片中只有一個主要浮水印的情境。"
            )
            yolo_imgsz = gr.Slider(
                minimum=320,
                maximum=1280,
                value=640,
                step=32,
                label="YOLO Image Size (imgsz)",
                info="YOLO 模型推論時使用的影像尺寸。較小的值可加速偵測，但可能影響小目標的偵測精度。"
            )
        
        with gr.Column(visible=False) as florence_options:
            rotate_angle_step = gr.Slider(
                minimum=0,
                maximum=90,
                value=0,
                step=5,
                label="Rotate Angle Step",
                info="旋轉角度步進值，0 表示不旋轉。例如：60 表示以 60 度為步進角度旋轉進行偵測[0,60,120,180,240,360]共偵測6次。"
            )
            tiles_per_axis = gr.Slider(
                minimum=1,
                maximum=10,
                value=5,
                step=1,
                label="Florence-2 Tiling Per Axis",
                info="Florence-2 模型在 Tiling 模式下，每邊切分的區塊數量。數值越高 偵測越精確，但耗時越長。"
            )
            overlap_ratio = gr.Slider(
                minimum=0.0,
                maximum=0.5,
                value=0.15,
                step=0.05,
                label="Florence-2 Tile Overlap Ratio",
                info="切片間的重疊比例。0.15 表示重疊 15%。若浮水印常被切斷偵測不到，可調高此值。"
            )
            model_size = gr.Radio(
                ["base", "large"],
                value="base",
                label="Florence-2 Model Size",
                info="Florence-2 模型的大小。'large' 模型效果較好但需要更多顯存，'base' 模型顯存占用較少。"
            )
            watermark_text = gr.Textbox(
                label="Florence Watermark Text Prompt",
                value="watermark",
                info="Florence-2 模型用於識別浮水印的文字提示。例如：『white English watermark』。"
            )

    with gr.Accordion("Video Specific Options", open=False):
        use_first_frame_mask = gr.Checkbox(
            label="Use First Frame Mask for Videos",
            value=False,
            info="影片處理時，是否只在第一幀偵測浮水印，並將其遮罩套用到所有後續影格。可提升處理速度與一致性，但不適用於浮水印位置會變動的影片。"
        )
        video_batch_size = gr.Slider(
            minimum=1,
            maximum=64,
            value=8,
            step=1,
            label="Video Batch Size",
            info="處理影片時一次載入記憶體並處理的影格數量。數值越大可提升 GPU 使用率，但需要更多 VRAM。"
        )

    def toggle_model_options(model):
        if model == "yolo":
            return gr.update(visible=True), gr.update(visible=False)
        else:
            return gr.update(visible=False), gr.update(visible=True)

    model_selector.change(toggle_model_options, model_selector, [yolo_options, florence_options])

    process_image_button.click(
        fn=process_media,
        inputs=[
            model_selector, image_input, conf_threshold, iou_threshold, single_detection, yolo_imgsz,
            model_size, watermark_text, use_first_frame_mask, video_batch_size,
            resize_limit, expand, max_bbox_percent, half_precision, lama_scale, tiles_per_axis, overlap_ratio, rotate_angle_step
        ],
        outputs=[image_output, image_status]
    )

    process_video_button.click(
        fn=process_media,
        inputs=[
            model_selector, video_input, conf_threshold, iou_threshold, single_detection, yolo_imgsz,
            model_size, watermark_text, use_first_frame_mask, video_batch_size,
            resize_limit, expand, max_bbox_percent, half_precision, lama_scale, tiles_per_axis, overlap_ratio, rotate_angle_step
        ],
        outputs=[video_output, video_status]
    )

if __name__ == "__main__":
    demo.launch(share=True)