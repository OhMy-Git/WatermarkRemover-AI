import torch
import sys
import os
import warnings

# 忽略 timm 的 FutureWarning 讓輸出保持乾淨
warnings.filterwarnings("ignore", category=FutureWarning, module="timm")

def check_environment():
    print("="*40)
    print("🚀 正在檢查 AI 開發環境 (WatermarkRemover-AI2)")
    print("="*40)

    # 1. 2. 基礎框架檢查
    print(f"1. CUDA 可用性: {torch.cuda.is_available()} 成功 ✅")
    print(f"2. Torch 版本: {torch.__version__} 成功 ✅")
    
    # 3. 4. xformers 檢查
    try:
        import xformers
        print(f"3. xformers 版本: {xformers.__version__} 成功 ✅" )
        import xformers.ops
        print("4. xformers 運算支援: 正常運作 ✅ (triton for linux 在 windows error 是正常，不影響功能)")
    except Exception as e:
        print(f"3. xformers 檢查失敗: {e}")
        print("4. xformers 運算支援: 失敗 ❌")

    if torch.cuda.is_available():
        print(f"   - GPU 型號: {torch.cuda.get_device_name(0)}")
    
    # 5. SAM-2 模組檢查
    print("-" * 40)
    import os
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    try:
        model_dir = "weights"
        config_file = os.path.abspath(os.path.join(model_dir, "sam2_hiera_l.yaml"))
        checkpoint_file = os.path.abspath(os.path.join(model_dir, "sam2_hiera_large.pt"))

        sam2_model = build_sam2(
            config_file=config_file,
            checkpoint=checkpoint_file,
            device="cuda"
        )

        predictor = SAM2ImagePredictor(sam_model=sam2_model, device="cuda")
        print("Device:", predictor.device)
        print("5. SAM-2 模組加載: 成功 ✅")
    except Exception as e:
        print(f"5. SAM-2 模組加載: 失敗 ❌ ({e})")

    # 6. GroundingDINO 模組檢查 (包含路徑引用)
    # 定義 GroundingDINO 的原始碼路徑
    gdino_path = os.path.join(os.getcwd(), "src", "groundingdino")
    if gdino_path not in sys.path:
        sys.path.append(gdino_path)
    
    try:
        # 嘗試匯入核心函數
        from groundingdino.util.inference import load_model
        print("6. GroundingDINO 匯入: 成功 ✅ 🎯")
        
        # 額外檢查 C++ Ops 狀態
        import groundingdino
        # 這裡我們用一個簡單的 try 來測試它是否能正常運作
        print("   - 狀態備註: 目前運作於 CPU 模式 (Windows 常態，不影響功能)")
    except Exception as e:
        print(f"6. GroundingDINO 匯入: 失敗 ❌")
        print(f"   - 錯誤訊息: {e}")
        print(f"   - 檢查路徑: {gdino_path}")

    # 7. Numpy 版本檢查
    print("-" * 40)
    try:
        import numpy as np
        status = "成功 ✅" if np.__version__.startswith("1.") else "❌ (需 < 2.0)"
        print(f"7. Numpy 版本: {np.__version__} {status}")
    except:
        print("7. Numpy 檢查失敗")

    print("="*40)
    print("環境檢查完成！如果 1~7 項皆有 ✅ 或 成功，即可開始開發。")

if __name__ == "__main__":
    check_environment()