import cv2
import numpy as np
import onnxruntime as ort
import scipy.special
import time
import os
import matplotlib.pyplot as plt # Added for plotting
import pandas as pd # Added for smoothing

# --- Constants ---
IMG_WIDTH = 800
IMG_HEIGHT = 288
MODEL_IMG_WIDTH = 1640
MODEL_IMG_HEIGHT = 590
lane_colors = [(0, 255, 0), (0, 255, 0), (0, 255, 0), (0, 255, 0)]
culane_row_anchor = [121, 131, 141, 150, 160, 170, 180, 189, 199, 209, 219, 228, 238, 248, 258, 267, 277, 287]
# --- Model Configuration ---
class ModelConfig():
    def __init__(self, img_w, img_h, row_anchor, griding_num, cls_num_per_lane, use_aux=False):
        self.img_w = img_w
        self.img_h = img_h
        self.row_anchor = row_anchor
        self.griding_num = griding_num
        self.cls_num_per_lane = cls_num_per_lane
        self.use_aux = use_aux
# --- Preprocessing ---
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
def process_output(output, cfg):
    processed_output = output[0] if isinstance(output, list) else output
    processed_output = processed_output[0]
    prob = scipy.special.softmax(processed_output[:-1, :, :], axis=0)
    idx = np.arange(cfg.griding_num) + 1
    idx = idx.reshape(-1, 1, 1)
    if prob.shape[0] != idx.shape[0]:
         idx = np.linspace(1, prob.shape[0], prob.shape[0]).reshape(-1, 1, 1)
    loc = np.sum(prob * idx, axis=0)
    processed_output_argmax = np.argmax(processed_output, axis=0)
    loc[processed_output_argmax == cfg.griding_num] = 0
    processed_output = loc
    col_sample = np.linspace(0, MODEL_IMG_WIDTH - 1, cfg.griding_num)
    col_sample_w = col_sample[1] - col_sample[0]
    lanes_points = []
    lanes_detected = []
    max_lanes = processed_output.shape[1]
    for lane_num in range(max_lanes):
        lane_points = []
        if np.sum(processed_output[:, lane_num] != 0) > 2:
            lanes_detected.append(True)
            for point_num in range(processed_output.shape[0]):
                 if processed_output[point_num, lane_num] > 0:
                    x_frac = processed_output[point_num, lane_num]
                    x = int(x_frac * col_sample_w)
                    anchor_idx = cfg.cls_num_per_lane - 1 - point_num
                    if 0 <= anchor_idx < len(cfg.row_anchor):
                         y = int(MODEL_IMG_HEIGHT * (cfg.row_anchor[anchor_idx] / IMG_HEIGHT))
                         x = max(0, min(x, MODEL_IMG_WIDTH - 1))
                         y = max(0, min(y, MODEL_IMG_HEIGHT - 1))
                         lane_points.append((x, y))
            if lane_points:
                 lanes_points.append(lane_points)
            else:
                 if lanes_detected:
                    lanes_detected[-1] = False
                 lanes_points.append([])
        else:
            lanes_detected.append(False)
            lanes_points.append([])
    return lanes_points, np.array(lanes_detected)
# --- Drawing ---
def draw_lanes(input_img, lanes_points, lanes_detected, target_width, target_height):
    vis_img = cv2.resize(input_img, (target_width, target_height))
    x_scale = target_width / MODEL_IMG_WIDTH
    y_scale = target_height / MODEL_IMG_HEIGHT
    for i, pts in enumerate(lanes_points):
        if i < len(lanes_detected) and lanes_detected[i] and pts and len(pts) >= 2:
            scaled_pts = [(int(p[0] * x_scale), int(p[1] * y_scale)) for p in pts]
            pts_arr = np.array(scaled_pts, dtype=np.int32)
            pts_arr = pts_arr.reshape((-1, 1, 2))
            cv2.polylines(vis_img, [pts_arr], isClosed=False,
                          color=lane_colors[i % len(lane_colors)],
                          thickness=2, lineType=cv2.LINE_AA)
    return vis_img
# ---------------------------------------------------------------------------

# --- ONNX Lane Detector Class ---
class ONNXLaneDetector:
    def __init__(self, onnx_path, use_cuda=True):
        self.onnx_path = onnx_path
        self.use_cuda = use_cuda
        providers = []
        provider_options = []
        if use_cuda and 'CUDAExecutionProvider' in ort.get_available_providers():
             providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
             provider_options = [{'device_id': 0}, {}]
             print("Attempting to use ONNX Runtime with CUDAExecutionProvider.")
        else:
            providers = ['CPUExecutionProvider']
            provider_options = [{}]
            if use_cuda:
                 print("CUDAExecutionProvider not available or requested. Using CPUExecutionProvider.")
            else:
                 print("Using ONNX Runtime with CPUExecutionProvider.")
        try:
            so = ort.SessionOptions()
            self.session = ort.InferenceSession(onnx_path, sess_options=so, providers=providers, provider_options=provider_options)
            actual_provider = self.session.get_providers()
            print(f"✅ ONNX Runtime session created using providers: {actual_provider}")
            if 'CUDAExecutionProvider' not in actual_provider and use_cuda:
                print("Warning: CUDAExecutionProvider was requested but is not being used. Check installation/compatibility.")
            self.input_name = self.session.get_inputs()[0].name
            self.input_shape = self.session.get_inputs()[0].shape
            self.output_names = [output.name for output in self.session.get_outputs()]
            print(f"   Model loaded: {onnx_path}")
            print(f"   Input: {self.input_name}, Shape: {self.input_shape}")
            print(f"   Outputs: {self.output_names}")
        except Exception as e:
            print(f"Error loading ONNX model or creating session: {e}")
            print(f"Available providers: {ort.get_available_providers()}")
            raise e

    def detect(self, frame_nchw):
        output = self.session.run(self.output_names, {self.input_name: frame_nchw})
        return output

    def release(self):
        if hasattr(self, 'session'):
            del self.session
        print("ONNX Runtime session released.")

# --- Main Function ---
def main():
    onnx_path = "ultrafast_lane_detector.onnx"
    video_path = "VIDEO/10.mp4"
    output_dir = None
    show_window = False

    if not os.path.exists(onnx_path):
        print(f"Error: ONNX model file not found at {onnx_path}")
        return
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    cfg = ModelConfig(MODEL_IMG_WIDTH, MODEL_IMG_HEIGHT, culane_row_anchor, griding_num=200, cls_num_per_lane=18)
    try:
        detector = ONNXLaneDetector(onnx_path, use_cuda=True)
    except Exception as e:
        print(f"Failed to initialize ONNX detector: {e}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        detector.release()
        return

    frame_count = 0
    total_latency = 0.0
    latencies = []
    fps_values = []

    if show_window:
        cv2.namedWindow("Benchmark - ONNX (CUDA) + CPU PostProc", cv2.WINDOW_NORMAL)

    print(f"\nStarting benchmark for {os.path.basename(__file__)}...")
    overall_start_time = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video.")
            break

        start_time = time.perf_counter()

        input_tensor = preprocess_frame(frame, IMG_WIDTH, IMG_HEIGHT)
        output_list = detector.detect(input_tensor)
        lanes_points, lanes_detected = process_output(output_list, cfg)

        end_time = time.perf_counter()

        latency_ms = (end_time - start_time) * 1000
        instantaneous_fps = 1000.0 / latency_ms if latency_ms > 0 else 0

        total_latency += latency_ms
        latencies.append(latency_ms)
        fps_values.append(instantaneous_fps)
        frame_count += 1

        if frame_count % 30 == 0:
             print(f"Frame: {frame_count}, Latency: {latency_ms:.2f} ms, FPS: {instantaneous_fps:.2f}")

        if show_window or output_dir:
             vis_frame = draw_lanes(frame, lanes_points, lanes_detected, IMG_WIDTH, IMG_HEIGHT)
             text = f"Lat: {latency_ms:.1f}ms FPS: {instantaneous_fps:.1f}"
             cv2.putText(vis_frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
             if output_dir:
                  cv2.imwrite(os.path.join(output_dir, f"frame_{frame_count:04d}.jpg"), vis_frame)
             if show_window:
                 cv2.imshow("Benchmark - ONNX (CUDA) + CPU PostProc", vis_frame)
                 if cv2.waitKey(1) & 0xFF == ord('q'):
                     break

    overall_end_time = time.perf_counter()
    print("\nBenchmark finished.")

    if frame_count > 0:
        total_time_sec = overall_end_time - overall_start_time
        avg_latency_ms = total_latency / frame_count
        avg_fps_overall = frame_count / total_time_sec if total_time_sec > 0 else 0

        print(f"\n--- Results ({os.path.basename(__file__)}) ---")
        print(f"Total Frames Processed: {frame_count}")
        print(f"Total Time Elapsed: {total_time_sec:.2f} seconds")
        print(f"Average Latency: {avg_latency_ms:.2f} ms")
        print(f"Overall Average FPS: {avg_fps_overall:.2f}")

        # --- Calculate Moving Averages ---
        window_size = 30 # Adjust this value to change smoothing level
        if frame_count >= window_size:
            print(f"Calculating moving average with window size: {window_size}")
            smoothed_latencies = pd.Series(latencies).rolling(window=window_size, center=True, min_periods=1).mean().tolist()
            smoothed_fps = pd.Series(fps_values).rolling(window=window_size, center=True, min_periods=1).mean().tolist()
        else:
            print(f"Frame count ({frame_count}) is less than window size ({window_size}). Plotting raw data.")
            smoothed_latencies = latencies
            smoothed_fps = fps_values

        # --- Generate and Save Smoothed Performance Plot ---
        try:
            frame_numbers = range(1, frame_count + 1)
            fig, ax1 = plt.subplots(figsize=(15, 7))

            # Plot Smoothed Latency (Red, Left Y-axis)
            color = 'tab:red'
            ax1.set_xlabel('Frame Number')
            ax1.set_ylabel('Smoothed Latency (ms)', color=color)
            ln1 = ax1.plot(frame_numbers, smoothed_latencies, color=color, linestyle='-', marker=None, linewidth=1.5, label=f'Smoothed Latency (ms, window={window_size})')
            ax1.tick_params(axis='y', labelcolor=color)
            ax1.grid(True, axis='x', linestyle='--', linewidth=0.5)

            # Create Secondary Y-axis for Smoothed FPS
            ax2 = ax1.twinx()
            color = 'tab:blue'
            ax2.set_ylabel('Smoothed Instantaneous FPS', color=color)
            ln2 = ax2.plot(frame_numbers, smoothed_fps, color=color, linestyle='-', marker=None, linewidth=1.5, label=f'Smoothed FPS (window={window_size})')
            ax2.tick_params(axis='y', labelcolor=color)

            # Title and Legend
            plt.title(f"Smoothed Per-Frame Performance - ONNX (CUDA) + CPU PostProc ({os.path.basename(video_path)})")
            lns = ln1 + ln2
            labs = [l.get_label() for l in lns]
            ax1.legend(lns, labs, loc='upper right')

            fig.tight_layout()

            # Save the plot
            plot_filename = f"smoothed_performance_chart_onnx_cuda_{os.path.splitext(os.path.basename(video_path))[0]}_win{window_size}.png"
            plt.savefig(plot_filename)
            plt.close(fig)
            print(f"\nSmoothed performance plot saved to: {plot_filename}")

        except ImportError:
            print("\nPandas or Matplotlib not found. Skipping plot generation.")
            print("Please install them using: pip3 install pandas matplotlib")
        except Exception as e:
            print(f"\nCould not generate or save plot: {e}")
    else:
        print("No frames were processed.")

    cap.release()
    detector.release()
    if show_window:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()