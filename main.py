import io
import os
import sys
import tempfile
import subprocess
import shutil
# 強制設定 stdout 使用 UTF-8 避免 Windows 亂碼
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import cv2
import time
import argparse
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from loguru import logger
from transformers import AutoProcessor, AutoModelForCausalLM
from enum import Enum

# 如果有安裝 ultralytics 則引入，若無則在 YOLO 模式下會報錯
try:
    from ultralytics.models.yolo import YOLO
except ImportError:
    YOLO = None

# --- 全域設定 ---
IMAGE_EXTS = { ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}
LAMA_MODEL_PATH = Path("models") / "big-lama.pt"

class TaskType(str, Enum):
    OPEN_VOC_DET = "<OPEN_VOCABULARY_DETECTION>"

def extreme_preprocess(image: np.ndarray) -> np.ndarray:
    """強化文字邊緣，讓淡色浮水印浮現"""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    # 使用激進的局部對比增強
    clahe = cv2.createCLAHE(clipLimit=12.0, tileGridSize=(4, 4))
    l = clahe.apply(l)
    img_enh = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
    # 銳利化濾鏡
    kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    return cv2.filter2D(img_enh, -1, kernel)

def rotate_image(image: np.ndarray, angle: float):
    """旋轉影像"""
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated, M

def rotate_bbox(bbox, M_inv):
    """將 Bbox 坐標旋轉回原始位置"""
    x1, y1, x2, y2 = bbox
    pts = np.array([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float32)
    transformed = cv2.transform(pts, M_inv)[0]
    return [np.min(transformed[:,0]), np.min(transformed[:,1]), np.max(transformed[:,0]), np.max(transformed[:,1])]

def identify(task_prompt, image, text_input, model, processor, device):
    """執行 Florence-2 推理"""
    prompt = task_prompt.value + text_input
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    target_dtype = next(model.parameters()).dtype
    inputs = {k: v.to(device).to(target_dtype) if v.is_floating_point() else v.to(device) for k, v in inputs.items()}
    with torch.inference_mode():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"], 
            pixel_values=inputs["pixel_values"], 
            max_new_tokens=1024, 
            num_beams=3
        )
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    return processor.post_process_generation(generated_text, task=task_prompt.value, image_size=(image.shape[1], image.shape[0]))

def get_mask_advanced(image: np.ndarray, model, processor, device: str, args) -> np.ndarray:
    """Florence-2 專屬：進階 Tiling 偵測邏輯"""
    h, w = image.shape[:2] # 取得影像尺寸
    final_mask = np.zeros((h, w), dtype=np.uint8)

    tiles_per_axis = getattr(args, "tiles_per_axis", 5)  # 預設 5x5 切片
    ratio = getattr(args, "overlap_ratio", 0.15) #從 args 讀取 overlap 比例，若讀不到則預設 0.15
    tile_h, tile_w = h // tiles_per_axis, w // tiles_per_axis
    overlap = int(min(tile_h, tile_w) * ratio) # <-- 使用動態 overlap 比例

    tiles_coords = []
    for row in range(tiles_per_axis):
        for col in range(tiles_per_axis):
            y1 = max(0, row * tile_h - overlap)
            x1 = max(0, col * tile_w - overlap)
            y2 = min(h, (row + 1) * tile_h + overlap)
            x2 = min(w, (col + 1) * tile_w + overlap)
            tiles_coords.append((y1, x1, y2, x2))

    search_text = args.watermark_text if args.watermark_text else "watermark"
    # 根據 rotate_angle_step 參數生成角度列表
    rotate_angle_step = getattr(args, "rotate_angle_step", 0)
    if rotate_angle_step == 0:
        angles = [0]  # 不旋轉
    else:
        # 生成從 0 到 360 度的步進角度列表
        angles = list(range(0, 360, rotate_angle_step))

    logger.info(f"--- 啟動 Tiling 切片偵測 ({tiles_per_axis**2} 區塊) ---")

    for i, (y1, x1, y2, x2) in enumerate(tiles_coords):
        tile = image[int(y1):int(y2), int(x1):int(x2)]
        for angle in angles:
            rotated_img, M = rotate_image(tile, angle)
            M_inv = cv2.invertAffineTransform(M)
            processed = extreme_preprocess(rotated_img)
            
            parsed = identify(TaskType.OPEN_VOC_DET, processed, search_text, model, processor, device)
            
            if TaskType.OPEN_VOC_DET.value in parsed:
                bboxes = parsed[TaskType.OPEN_VOC_DET.value].get("bboxes", [])
                count = 0
                for bbox in bboxes:
                    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
                    if (bw * bh) / (w * h) > (args.max_bbox_percent / 100.0):
                        continue
                        
                    rb = rotate_bbox(bbox, M_inv)
                    ox1, oy1, ox2, oy2 = int(rb[0]+x1), int(rb[1]+y1), int(rb[2]+x1), int(rb[3]+y1)
                    cv2.rectangle(final_mask, (max(0, ox1-args.expand), max(0, oy1-args.expand)), 
                                  (min(w, ox2+args.expand), min(h, oy2+args.expand)), 255, -1)
                    count += 1
                if count > 0:
                    logger.info(f"區塊 {i+1} 角度 {angle:3d}°: 偵測到 {count} 個目標")

    if np.any(final_mask):
        # 使用使用者傳入的 expand 參數作為基礎
        expand_size = int(args.expand) if 'args' in locals() else 5
        
        # 1. 為了不讓矩形直接相連，先做輕微的侵蝕 (Erosion) 讓框與框產生間隙
        # 這是為了解決浮水印太密集導致整個區域被塗白的問題
        kernel_sep = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        final_mask = cv2.erode(final_mask, kernel_sep, iterations=1)

        # 2. 進行「圓形」或「橢圓形」膨脹，而不是矩形
        # 這可以讓文字邊角比較圓潤，不會像方塊一樣生硬
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (expand_size*2+1, expand_size*2+1))
        final_mask = cv2.dilate(final_mask, kernel_dilate, iterations=1)

        # 3. 強力羽化 (Blur): 這是讓 LaMa 修復自然的靈魂
        # 邊緣越模糊，AI 融合背景的能力越強
        #blur_val = max(5, expand_size * 2 + 1) # 確保為奇數
        #blur_val = max(1, 3)  # 確保為奇數
        #final_mask = cv2.GaussianBlur(final_mask, (blur_val, blur_val), 0)

    return final_mask

def process_image(path, model, processor, lama, args):
    img_bgr = cv2.imread(str(path))
    if img_bgr is None: return
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    # 分支：偵測模式
    if args.model == 'yolo':
        if model is None:
            logger.error("YOLO 模型未正確載入，請檢查 ultralytics 是否安裝")
            return
        results = model.predict(img_rgb, imgsz=args.yolo_imgsz, conf=args.conf_threshold, iou=args.iou_threshold, verbose=False)
        mask = np.zeros(img_rgb.shape[:2], dtype=np.uint8)
        boxes = results[0].boxes.xyxy.cpu().numpy()
        if args.single_detection and len(boxes) > 0:
            boxes = boxes[:1]
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(mask, (x1-args.expand, y1-args.expand), (x2+args.expand, y2+args.expand), 255, -1)
    else:
        mask = get_mask_advanced(img_rgb, model, processor, args.device, args)
    
    # 診斷用 Mask 輸出
    mask_diag_path = Path(args.output) / f"{path.stem}_mask.png"
    cv2.imwrite(str(mask_diag_path), mask)

    if np.any(mask):
        orig_h, orig_w = img_rgb.shape[:2]
        target_h = int(((min(orig_h, args.resize_limit) + 7) // 8) * 8 * args.lama_scale)
        target_w = int(((min(orig_w, args.resize_limit) + 7) // 8) * 8 * args.lama_scale)
        target_h, target_w = ((target_h+7)//8)*8, ((target_w+7)//8)*8

        img_pil = Image.fromarray(img_rgb).resize((target_w, target_h), Image.Resampling.LANCZOS)
        mask_pil = Image.fromarray(mask).resize((target_w, target_h), Image.Resampling.NEAREST)
        
        img_t = torch.from_numpy(np.array(img_pil).astype(np.float32)/255.0).permute(2,0,1).unsqueeze(0).to(args.device)
        mask_t = (torch.from_numpy(np.array(mask_pil).astype(np.float32)/255.0).unsqueeze(0).unsqueeze(0) > 0.5).float().to(args.device)
        
        with torch.no_grad():
            res = lama(img_t * (1 - mask_t), mask_t)
            res = (np.clip(res[0].permute(1,2,0).cpu().numpy(), 0, 1) * 255).astype(np.uint8)
            final = np.array(Image.fromarray(res).resize((orig_w, orig_h), Image.Resampling.LANCZOS))
    else:
        final = img_rgb
        logger.warning(f"{path.name} 未偵測到浮水印位置")

    save_path = Path(args.output) / (path.stem + "_no_watermark" + path.suffix)
    cv2.imwrite(str(save_path), cv2.cvtColor(final, cv2.COLOR_RGB2BGR))
    logger.info(f"已儲存圖片: {save_path}")

def process_video(path, detection_model, detection_processor, lama_model, args):
    """處理影片 - 改進版"""
    logger.info(f"處理影片: {path.name}")
    
    # 打開影片
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        logger.error(f"無法打開影片: {path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 創建臨時目錄和文件
    tmp_dir = Path(tempfile.mkdtemp())
    tmp_video = tmp_dir / "tmp_no_audio.mp4"
    
    # 使用更兼容的編碼格式
    # 使用正確的數值方式避免類型檢查問題
    fourcc = 1983148141  # 'm', 'p', '4', 'v' 的正確數值表示 (0x7634706d)
    out = cv2.VideoWriter(str(tmp_video), fourcc, fps, (width, height))

    # 處理所有幀
    batch_frames_rgb = []
    last_mask = None
    last_frame = None
    same_frame_count = 0
    SKIP_SAME_FRAMES = 10  # 連續相同幀的最大跳過次數

    frame_count = 0
    while True:
        ret, frame_bgr = cap.read()
        
        if ret:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            
            # 記錄當前幀，不再跳過相同幀（避免掉幀）
            last_frame = frame_rgb.copy()
            batch_frames_rgb.append(frame_rgb)
        
        is_batch_full = len(batch_frames_rgb) == args.video_batch_size
        is_last_batch = (not ret) and (len(batch_frames_rgb) > 0)

        if is_batch_full or is_last_batch:
            # --- Batch Detection ---
            batch_masks = []
            if args.use_first_frame_detection and last_mask is not None:
                batch_masks = [last_mask] * len(batch_frames_rgb)
            else:
                if args.model == 'yolo':
                    # Run YOLO detection on the entire batch at once
                    # 降低YOLO檢測解析度，加速檢測
                    yolo_results = detection_model.predict(
                        batch_frames_rgb,
                        imgsz=args.yolo_imgsz,
                        conf=args.conf_threshold,
                        iou=args.iou_threshold,
                        verbose=False,
                        half=args.half_precision,  # 啟用半精度檢測
                        device=args.device
                    )

                    # Create masks from the batch results
                    for i, result in enumerate(yolo_results):
                        boxes = result.boxes.xyxy.cpu().numpy()
                        if args.single_detection and len(boxes) > 0:
                            boxes = boxes[:1]
                        
                        mask = np.zeros(batch_frames_rgb[i].shape[:2], dtype=np.uint8)
                        if boxes.size == 0:
                            batch_masks.append(mask)
                            continue
                        
                        img_area = batch_frames_rgb[i].shape[0] * batch_frames_rgb[i].shape[1]
                        for box in boxes:
                            x1, y1, x2, y2 = map(int, box)
                            if img_area > 0 and ((x2 - x1) * (y2 - y1) / img_area) * 100.0 > args.max_bbox_percent:
                                continue
                            x1, y1, x2, y2 = max(0, x1 - args.expand), max(0, y1 - args.expand), min(batch_frames_rgb[i].shape[1], x2 + args.expand), min(batch_frames_rgb[i].shape[0], y2 + args.expand)
                            mask[y1:y2, x1:x2] = 255
                        batch_masks.append(mask)
                    
                    if batch_masks:
                        last_mask = batch_masks[-1]
                else: # Florence (remains single-frame processing in loop)
                    for frame_rgb in batch_frames_rgb:
                        mask = get_mask_advanced(frame_rgb, detection_model, detection_processor, args.device, args)
                        batch_masks.append(mask)
                        last_mask = mask

            # 保存首幀遮罩（如果啟用了首幀遮罩功能）
            if args.use_first_frame_detection and len(batch_frames_rgb) > 0 and last_mask is not None:
                # 只在處理第一個批次時保存首幀遮罩
                if frame_count == 0:
                    first_frame_mask_path = Path(args.output) / f"{path.stem}_first_frame_mask.png"
                    cv2.imwrite(str(first_frame_mask_path), last_mask)
                    logger.info(f"已儲存首幀遮罩: {first_frame_mask_path}")
            
            # --- Batch Inpainting ---
            frames_to_inpaint = []
            masks_to_inpaint = []
            inpaint_indices = []

            for i, (frame, mask) in enumerate(zip(batch_frames_rgb, batch_masks)):
                if np.any(mask):
                    frames_to_inpaint.append(frame)
                    masks_to_inpaint.append(mask)
                    inpaint_indices.append(i)
            
            final_batch_frames = list(batch_frames_rgb)
            if frames_to_inpaint:
                # 並行優化：如果有多个GPU，可以考慮數據並行
                # 這裡保持簡化實現，使用單線程處理
                for i, (frame, mask) in enumerate(zip(frames_to_inpaint, masks_to_inpaint)):
                    if np.any(mask):
                        orig_h, orig_w = frame.shape[:2]
                        target_h = int(((min(orig_h, args.resize_limit) + 7) // 8) * 8 * args.lama_scale)
                        target_w = int(((min(orig_w, args.resize_limit) + 7) // 8) * 8 * args.lama_scale)
                        target_h, target_w = ((target_h+7)//8)*8, ((target_w+7)//8)*8

                        img_pil = Image.fromarray(frame).resize((target_w, target_h), Image.Resampling.LANCZOS)
                        mask_pil = Image.fromarray(mask).resize((target_w, target_h), Image.Resampling.NEAREST)
                        
                        img_t = torch.from_numpy(np.array(img_pil).astype(np.float32)/255.0).permute(2,0,1).unsqueeze(0).to(args.device)
                        mask_t = (torch.from_numpy(np.array(mask_pil).astype(np.float32)/255.0).unsqueeze(0).unsqueeze(0) > 0.5).float().to(args.device)
                        
                        with torch.no_grad():
                            res = lama_model(img_t * (1 - mask_t), mask_t)
                            res = (np.clip(res[0].permute(1,2,0).cpu().numpy(), 0, 1) * 255).astype(np.uint8)
                            inpainted_frame = np.array(Image.fromarray(res).resize((orig_w, orig_h), Image.Resampling.LANCZOS))
                        
                        # 將修復後的幀放回對應位置
                        final_batch_frames[inpaint_indices[i]] = inpainted_frame

            # --- Batch Write ---
            for frame_rgb in final_batch_frames:
                out.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))

            frame_count += len(batch_frames_rgb)
            logger.info(f"已處理 {frame_count} 幀")

            batch_frames_rgb.clear()

        if not ret:
            break

    cap.release()
    out.release()

    # Add suffix to output filename to avoid overwriting original
    out_filename = path.stem + "_no_watermark" + path.suffix
    output_path = Path(args.output) / out_filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        # 檢查硬體加速
        video_codec = "libx264"
        if args.device == "cuda":
            try:
                subprocess.check_output(["ffmpeg", "-h", "encoder=h264_nvenc"], stderr=subprocess.STDOUT)
                video_codec = "h264_nvenc"
                logger.info("使用 NVIDIA GPU (h264_nvenc) 進行硬體加速視頻編碼。")
            except (subprocess.SubprocessError, FileNotFoundError):
                logger.warning("未找到 h264_nvenc 編碼器，將使用 CPU (libx264) 進行視頻編碼。")

        # 合併音頻
        cmd = ["ffmpeg", "-y", "-i", str(tmp_video), "-i", str(path), "-map", "0:v:0", "-map", "1:a?", "-c:v", video_codec, "-c:a", "copy", str(output_path)]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            logger.info(f"已合併音頻並輸出: {output_path.name}")
        except subprocess.SubprocessError as e:
            # 處理 ffmpeg 執行錯誤
            logger.warning(f"ffmpeg 執行錯誤: {e}. 將複製無音頻視頻。")
            shutil.copyfile(tmp_video, output_path)
    except Exception as e:
        logger.warning(f"合併音頻失敗: {e}. 將複製無音頻視頻。")
        shutil.copyfile(tmp_video, output_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

def main():
    parser = argparse.ArgumentParser()
    # 基礎參數
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model", default="florence", choices=["yolo", "florence"])
    parser.add_argument("--resize-limit", type=int, default=1024)
    parser.add_argument("--expand", type=int, default=12)
    parser.add_argument("--max-bbox-percent", type=float, default=10.0)
    parser.add_argument("--lama-scale", type=float, default=1.0)
    parser.add_argument("--half-precision", action="store_true", default=True)
    parser.add_argument("--no-half-precision", dest="half_precision", action="store_false")

    # Florence 專用
    parser.add_argument("--model-size", default="large")
    parser.add_argument("--watermark-text", default="watermark")
    parser.add_argument("--tiles-per-axis", type=int, default=5) # Florence Tiling 切片數量
    parser.add_argument("--overlap-ratio", type=float, default=0.15) # Florence 切片重疊比例
    parser.add_argument("--rotate-angle-step", type=int, default=0) # 旋轉角度步進值

    # YOLO 專用
    parser.add_argument("--yolo-model", default="models/yolo.pt")
    parser.add_argument("--conf-threshold", type=float, default=0.5)
    parser.add_argument("--iou-threshold", type=float, default=0.45)
    parser.add_argument("--yolo-imgsz", type=int, default=640)
    parser.add_argument("--single-detection", action="store_true")

    # 影片相關 (預留)
    parser.add_argument("--video-batch-size", type=int, default=8)
    parser.add_argument("--use-first-frame-detection", action="store_true")

    args = parser.parse_args()

    # 載入偵測模型
    det_model, det_proc = None, None
    if args.model == 'yolo':
        logger.info(f"載入 YOLO 模型: {args.yolo_model}")
        if YOLO is not None:
            det_model = YOLO(args.yolo_model)
        else:
            logger.error("YOLO 類別未正確匯入，請檢查 ultralytics 套件是否正確安裝")
            return
    else:
        m_name = f"microsoft/Florence-2-{args.model_size}"
        logger.info(f"正在載入 Florence 模型: {m_name}")
        det_model = AutoModelForCausalLM.from_pretrained(m_name, trust_remote_code=True).to(args.device).eval()
        if args.half_precision: det_model = det_model.half()
        det_proc = AutoProcessor.from_pretrained(m_name, trust_remote_code=True)
    
    # 載入修復模型
    try:
        lama = torch.jit.load(LAMA_MODEL_PATH, map_location=args.device)
    except:
        lama = torch.load(LAMA_MODEL_PATH, map_location=args.device)
    lama.to(args.device).eval()

    in_p = Path(args.input)
    files = [in_p] if in_p.is_file() else [f for f in in_p.iterdir() if f.suffix.lower() in IMAGE_EXTS]
    
    # 檢查是否為影片格式
    if in_p.is_file() and in_p.suffix.lower() in {'.mp4', '.avi', '.mov', '.mkv'}:
        logger.info("偵測到影片輸入，將使用影片處理模式")
        process_video(in_p, det_model, det_proc, lama, args)
    else:
        for f in files:
            process_image(f, det_model, det_proc, lama, args)
    
    logger.info("✅ 處理完成！")

if __name__ == "__main__":
    main()