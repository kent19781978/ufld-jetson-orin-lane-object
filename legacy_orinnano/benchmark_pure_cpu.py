import cv2
import numpy as np
import torch
import os
try:
    from ultrafastLaneDetector.model import parsingNet
except ImportError as e:
    print(f"❌ Error importing parsingNet: {e}")
    print("   Ensure this script is in the project root directory,")
    print("   and the 'ultrafastLaneDetector' directory with 'model.py' exists.")
    import sys
    sys.exit(1)
import scipy.special
import time
import matplotlib.pyplot as plt
import pandas as pd
import traceback

# --- Constants ---
IMG_WIDTH = 800
IMG_HEIGHT = 288
MODEL_IMG_WIDTH = 1640
MODEL_IMG_HEIGHT = 590
lane_colors = [(0, 255, 0), (0, 255, 0), (0, 255, 0), (0, 255, 0)]
# 雖然模型輸出奇怪，但我們先保留 CULane anchors，看看是否能在後處理中用到
culane_row_anchor = [121, 131, 141, 150, 160, 170, 180, 189, 199, 209, 219, 228, 238, 248, 258, 267, 277, 287]

# --- Model Configuration ---
class ModelConfig():
    """Stores model configuration."""
    # *** 需要根據 (5, 36, 100) 的實際含義調整 ***
    def __init__(self, img_w, img_h, row_anchor, griding_num, cls_num_per_lane, use_aux=True, backbone='18',
                 # 添加與 (5, 36, 100) 相關的參數 (示例)
                 output_dim1=5, output_dim2=36, output_dim3=100):
        self.img_w = img_w
        self.img_h = img_h
        self.row_anchor = row_anchor
        self.griding_num = griding_num # <-- 這個值可能需要改成 100?
        self.cls_num_per_lane = cls_num_per_lane # <-- 這個值可能需要改成 36?
        self.use_aux = use_aux
        self.backbone = backbone
        # 存儲實際輸出維度信息
        self.output_dim1 = output_dim1
        self.output_dim2 = output_dim2
        self.output_dim3 = output_dim3

# --- Preprocessing ---
# ... ( preprocess_frame 函數不變 ) ...
def preprocess_frame(frame, target_width, target_height):
    img_resized = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_normalized = img_rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_normalized = (img_normalized - mean) / std
    img_nchw = np.transpose(img_normalized, (2, 0, 1))[np.newaxis, ...]
    return img_nchw.astype(np.float32)


# --- Postprocessing (CPU based) ---
def process_output(output_np, cfg):
    """
    *** 警告：此函數需要根據 (5, 36, 100) 輸出的實際含義進行重寫 ***
    *** 當前的實現是基於錯誤假設，會返回無效結果 ***
    """
    print(f"--- Entering process_output with shape: {output_np.shape} ---") # 打印輸入形狀

    # 移除 batch 維度
    if output_np.ndim == 4 and output_np.shape[0] == 1:
        processed_output = output_np[0]
    elif output_np.ndim == 3:
        processed_output = output_np
    else:
        raise ValueError(f"Unexpected output shape: {output_np.shape}") # (5, 36, 100)

    # -------- 臨時處理：直接返回空結果，避免出錯 --------
    print("!!! WARNING: Using placeholder postprocessing due to unexpected model output shape. Results will be empty. !!!")
    num_lanes_assumed = 4 # 假設有 4 條線
    lanes_points = [[] for _ in range(num_lanes_assumed)]
    lanes_detected = np.array([False] * num_lanes_assumed)
    return lanes_points, lanes_detected
    # -------- ------------------------------------ --------

    # -------- 以下是基於錯誤假設 (201, 18, 4) 的代碼，會出錯 --------
    # expected_shape_prefix = (cfg.griding_num + 1, cfg.cls_num_per_lane)
    # if processed_output.shape[:2] != expected_shape_prefix:
    #      print(f"Warning: Output shape {processed_output.shape} doesn't match expected prefix {expected_shape_prefix}.")

    # num_lanes = processed_output.shape[2]

    # prob = scipy.special.softmax(processed_output[:-1, :, :], axis=0) # <--- 這裡的 shape 會不對
    # idx = np.arange(cfg.griding_num) + 1 # <--- griding_num 可能是錯的
    # idx = idx.reshape(-1, 1, 1)

    # loc = np.sum(prob * idx, axis=0) # <--- ValueError 會在這裡發生
    # # ... (後續代碼省略) ...
    # return lanes_points, np.array(lanes_detected)
    # -------- --------------------------------------------- --------


# --- Drawing ---
# ... ( draw_lanes 函數不變, 但因為 process_output 返回空結果, 所以不會畫線) ...
def draw_lanes(input_img, lanes_points, lanes_detected, target_width, target_height):
    vis_img = cv2.resize(input_img, (target_width, target_height))
    x_scale = target_width / MODEL_IMG_WIDTH
    y_scale = target_height / MODEL_IMG_HEIGHT
    for i, pts in enumerate(lanes_points): # lanes_points 現在是空的
         if i < len(lanes_detected) and lanes_detected[i] and pts and len(pts) >= 2:
            scaled_pts = [(int(p[0] * x_scale), int(p[1] * y_scale)) for p in pts]
            pts_arr = np.array(scaled_pts, dtype=np.int32)
            pts_arr = pts_arr.reshape((-1, 1, 2))
            cv2.polylines(vis_img, [pts_arr], isClosed=False,
                          color=lane_colors[i % len(lane_colors)],
                          thickness=2, lineType=cv2.LINE_AA)
    return vis_img

# --- Pure CPU Lane Detector Class (PyTorch - UFLD Version) ---
# ... ( PureCpuLaneDetector 類的 __init__ 和 detect 方法保持不變，使用修正後的 parsingNet 調用 ) ...
class PureCpuLaneDetector:
    def __init__(self, model_weights_path, cfg):
        """Initializes the PyTorch model and loads weights onto the CPU."""
        print("--- Initializing PureCpuLaneDetector (PyTorch - UFLD) ---")
        self.cfg = cfg
        self.model_weights_path = model_weights_path

        self.device = torch.device('cpu')
        print(f"Using device: {self.device}")

        print("Instantiating PyTorch model (parsingNet)...")
        num_lanes = 4 # Assume 4 lanes for CULane/TuSimple
        # *** 根據模型定義，cls_dim 需要匹配模型期望的輸入 ***
        # *** 如果模型輸出是 (5, 36, 100), 那麼 cls_dim 設為 (100+1, 36, 5) 是否合理？需要確認 ***
        # *** 暫時保持原來的計算方式，但可能需要在理解模型後調整 ***
        cls_dim = (cfg.griding_num + 1, cfg.cls_num_per_lane, num_lanes)
        print(f"  Using cls_dim for initialization (might need adjustment): {cls_dim}")
        print(f"  Using backbone: {cfg.backbone}")
        print(f"  Using use_aux: {cfg.use_aux}")

        self.model = parsingNet(
            pretrained=False,
            backbone=cfg.backbone,
            # size=(IMG_HEIGHT, IMG_WIDTH), # Check if needed
            cls_dim=cls_dim, # Pass the potentially adjusted cls_dim
            use_aux=cfg.use_aux
        )

        if not os.path.exists(self.model_weights_path):
            print(f"❌ Error: Model weights file not found at {self.model_weights_path}")
            raise FileNotFoundError(f"Model weights not found: {self.model_weights_path}")

        print(f"Loading weights from: {self.model_weights_path}")
        try:
            state_dict = torch.load(self.model_weights_path, map_location=self.device)['model']
            compatible_state_dict = {}
            model_keys = self.model.state_dict().keys()
            loaded_count = 0
            skipped_count = 0
            for k, v in state_dict.items():
                if k in model_keys and self.model.state_dict()[k].shape == v.shape:
                    compatible_state_dict[k] = v
                    loaded_count += 1
                else:
                    skipped_count += 1

            print(f"  Loaded {loaded_count} weight tensors, skipped {skipped_count}.")
            missing_keys, unexpected_keys = self.model.load_state_dict(compatible_state_dict, strict=False)
            if missing_keys: print(f"Warning: Missing keys in model state_dict: {missing_keys}")
            if unexpected_keys: print(f"Warning: Unexpected keys when loading: {unexpected_keys}")

            self.model.to(self.device)
            self.model.eval()
            print("✅ Model weights loaded and model set to eval mode.")

        except KeyError:
             print(f"❌ Error: Key 'model' not found in the weights file '{self.model_weights_path}'.")
             raise
        except Exception as e:
             print(f"❌ Error loading weights: {e}")
             traceback.print_exc()
             raise

        print("--- PureCpuLaneDetector Initialized ---")

    def detect(self, frame_nchw):
        """Performs inference using the PyTorch model on the CPU."""
        input_tensor = torch.from_numpy(frame_nchw).to(self.device)
        with torch.no_grad():
            output = self.model(input_tensor)

        if isinstance(output, tuple) and self.cfg.use_aux:
            output_tensor = output[1]
        elif isinstance(output, torch.Tensor):
            output_tensor = output
        elif isinstance(output, tuple) and not self.cfg.use_aux:
             output_tensor = output[0]
        else:
             raise TypeError(f"Unexpected output type from model: {type(output)}")

        output_np = output_tensor.cpu().numpy()
        return output_np # 返回 NumPy array

    def release(self):
        """Releases resources, mainly by deleting the model."""
        if hasattr(self, 'model'):
            del self.model
        print("Pure CPU (PyTorch) detector resources released.")


# --- Main Function ---
def main():
    # ... (路徑設定保持不變) ...
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_weights_path = os.path.join(script_dir, "models", "culane_18.pth")
    video_path = os.path.join(script_dir, "VIDEO", "10.mp4")
    output_dir_name = None
    show_window = False

    print(f"Checking for weights at: {model_weights_path}")
    if not os.path.exists(model_weights_path):
        print(f"❌ Error: PyTorch model weights file not found.")
        return
    print(f"Checking for video at: {video_path}")
    if not os.path.exists(video_path):
        print(f"Error: Video file not found.")
        return

    output_dir_abs = None
    if output_dir_name:
        output_dir_abs = os.path.join(script_dir, output_dir_name)
        # ... (創建目錄代碼) ...

    # --- Initialize Model Config ---
    print("Initializing Model Configuration...")
    # *** 這裡的 griding_num 和 cls_num_per_lane 可能需要根據模型輸出 (5, 36, 100) 調整 ***
    # *** 暫時保留，但在 process_output 中已禁用相關計算 ***
    cfg = ModelConfig(img_w=MODEL_IMG_WIDTH, img_h=MODEL_IMG_HEIGHT,
                      row_anchor=culane_row_anchor,
                      griding_num=200, # <-- 臨時保留，可能需要改成 100?
                      cls_num_per_lane=len(culane_row_anchor), # <-- 臨時保留，可能需要改成 36?
                      use_aux=True,
                      backbone='18')

    # --- Initialize Detector ---
    # ... (初始化 Detector 代碼不變) ...
    detector = None
    try:
        print("Initializing Detector...")
        detector = PureCpuLaneDetector(model_weights_path, cfg)
    except Exception as e:
        print(f"❌ Failed to initialize detector: {e}")
        traceback.print_exc()
        return


    # --- Initialize Video Capture ---
    # ... (初始化 Video Capture 代碼不變) ...
    print("Opening video capture...")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        if detector: detector.release()
        return


    # --- Initialize Benchmark Variables ---
    # ... (初始化 Benchmark 變數不變) ...
    frame_count = 0
    total_latency = 0.0
    latencies = []
    fps_values = []


    if show_window:
        cv2.namedWindow("Benchmark - Pure CPU (PyTorch) + CPU PostProc", cv2.WINDOW_NORMAL)

    # --- Start Benchmark ---
    print(f"\n🚀 Starting benchmark for {os.path.basename(__file__)}...")
    overall_start_time = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("\n🏁 End of video.")
                break

            start_time = time.perf_counter()

            # --- Processing Pipeline ---
            input_tensor_np = preprocess_frame(frame, IMG_WIDTH, IMG_HEIGHT)
            output_np = detector.detect(input_tensor_np) # 得到 (1, 5, 36, 100) 或 (5, 36, 100)
            # !!! process_output 現在會返回空結果 !!!
            lanes_points, lanes_detected = process_output(output_np, cfg)
            # --- End Pipeline ---

            end_time = time.perf_counter()

            # --- Metrics Calculation ---
            latency_ms = (end_time - start_time) * 1000
            instantaneous_fps = 1000.0 / latency_ms if latency_ms > 1e-6 else float('inf')

            total_latency += latency_ms
            latencies.append(latency_ms)
            fps_values.append(instantaneous_fps)
            frame_count += 1

            if frame_count % 20 == 0:
                 print(f"  Processed Frame: {frame_count}, Latency: {latency_ms:.2f} ms, FPS: {instantaneous_fps:.2f}")

            # --- Visualization (Optional) ---
            # !!! 因為 process_output 返回空，所以不會畫線 !!!
            if show_window or output_dir_abs:
                vis_frame = draw_lanes(frame, lanes_points, lanes_detected, IMG_WIDTH, IMG_HEIGHT)
                text = f"Lat: {latency_ms:.1f}ms FPS: {instantaneous_fps:.1f}"
                cv2.putText(vis_frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
                if output_dir_abs:
                     # ... (保存幀代碼) ...
                     pass
                if show_window:
                    cv2.imshow("Benchmark - Pure CPU (PyTorch) + CPU PostProc", vis_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("\nUser requested exit.")
                        break

    # ... (異常處理和 finally 區塊不變) ...
    except Exception as loop_e:
        print(f"\n❌ Error during processing loop: {loop_e}")
        traceback.print_exc()
    finally:
        overall_end_time = time.perf_counter()
        print("\n✅ Benchmark loop finished or exited.")

        # --- Final Statistics & Plotting (這部分仍然有效，但圖表上不會有線條被畫出) ---
        if frame_count > 0:
            # ... (計算統計數據) ...
            total_time_sec = overall_end_time - overall_start_time
            avg_latency_ms = total_latency / frame_count
            avg_fps_overall = frame_count / total_time_sec if total_time_sec > 0 else 0

            print(f"\n--- Results ({os.path.basename(__file__)}) ---")
            print(f"Total Frames Processed: {frame_count}")
            print(f"Total Time Elapsed:    {total_time_sec:.2f} seconds")
            print(f"Average Latency:       {avg_latency_ms:.2f} ms")
            print(f"Overall Average FPS:   {avg_fps_overall:.2f}")


            # --- Calculate Moving Averages (仍然計算) ---
            # ... (移動平均計算代碼) ...
            window_size = 30
            print(f"\nCalculating moving average with window size: {window_size}")
            try:
                if frame_count >= window_size:
                    smoothed_latencies = pd.Series(latencies).rolling(window=window_size, center=True, min_periods=1).mean().tolist()
                    fps_series = pd.Series(fps_values).replace([np.inf, -np.inf], np.nan)
                    smoothed_fps = fps_series.rolling(window=window_size, center=True, min_periods=1).mean().fillna(0).tolist()
                else:
                    print(f"  (Frame count ({frame_count}) < window size ({window_size}). Plotting raw data.)")
                    smoothed_latencies = latencies
                    smoothed_fps = pd.Series(fps_values).replace([np.inf, -np.inf], 0).tolist()
            except Exception as e:
                print(f"Error calculating moving average: {e}. Plotting raw data.")
                smoothed_latencies = latencies
                smoothed_fps = pd.Series(fps_values).replace([np.inf, -np.inf], 0).tolist()


            # --- Generate and Save Plot (仍然生成圖表框架) ---
            # ... (繪圖代碼) ...
            print("Generating performance plot...")
            try:
                frame_numbers = range(1, frame_count + 1)
                fig, ax1 = plt.subplots(figsize=(15, 7))

                color = 'tab:red'
                ax1.set_xlabel('Frame Number')
                ax1.set_ylabel('Smoothed Latency (ms)', color=color)
                ln1 = ax1.plot(frame_numbers, smoothed_latencies, color=color, linestyle='-', marker=None, linewidth=1.5, label=f'Smoothed Latency (ms, win={window_size})')
                ax1.tick_params(axis='y', labelcolor=color)
                ax1.grid(True, axis='x', linestyle='--', linewidth=0.5)

                ax2 = ax1.twinx()
                color = 'tab:blue'
                ax2.set_ylabel('Smoothed Instantaneous FPS', color=color)
                ln2 = ax2.plot(frame_numbers, smoothed_fps, color=color, linestyle='-', marker=None, linewidth=1.5, label=f'Smoothed FPS (win={window_size})')
                ax2.tick_params(axis='y', labelcolor=color)

                plot_title = f"Smoothed Performance - Pure CPU (PyTorch) ({os.path.basename(video_path)})"
                plt.title(plot_title)
                lns = ln1 + ln2
                labs = [l.get_label() for l in lns]
                ax1.legend(lns, labs, loc='upper right')

                fig.tight_layout()

                plot_filename_base = f"smoothed_performance_chart_pure_cpu_{os.path.splitext(os.path.basename(video_path))[0]}_win{window_size}.png"
                plot_save_path = os.path.join(script_dir, plot_filename_base)
                plt.savefig(plot_save_path)
                plt.close(fig)
                print(f"📈 Performance plot saved to: {plot_save_path}")

            except ImportError:
                print("\n❌ Pandas or Matplotlib not found. Skipping plot generation.")
            except Exception as e:
                print(f"\n❌ Could not generate or save plot: {e}")
                traceback.print_exc()


        else:
            print("No frames were processed.")

        # --- Cleanup ---
        print("Releasing resources...")
        cap.release()
        if detector: detector.release()
        if show_window:
            cv2.destroyAllWindows()
        print("Done.")

if __name__ == "__main__":
    main()