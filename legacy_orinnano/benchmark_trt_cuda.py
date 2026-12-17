import cv2
import numpy as np
import pycuda.driver as cuda
import pycuda.autoinit # Handles init and context creation/cleanup
import tensorrt as trt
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
    processed_output = output[0] if not cfg.use_aux else output[1][0]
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

# --- TensorRT Lane Detector Class ---
class TensorRTLaneDetector:
    def __init__(self, engine_path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        try:
            with open(engine_path, "rb") as f:
                self.engine = self.runtime.deserialize_cuda_engine(f.read())
        except Exception as e:
            print(f"Error loading TensorRT engine: {e}")
            raise e
        self.context = self.engine.create_execution_context()
        self.input_name = self.engine.get_binding_name(0)
        self.output_name = self.engine.get_binding_name(1)
        input_shape = self.engine.get_binding_shape(0)
        self.output_shape = self.engine.get_binding_shape(1)
        self.h_input = cuda.pagelocked_empty(trt.volume(input_shape), dtype=np.float32)
        self.h_output = cuda.pagelocked_empty(trt.volume(self.output_shape), dtype=np.float32)
        self.d_input = cuda.mem_alloc(self.h_input.nbytes)
        self.d_output = cuda.mem_alloc(self.h_output.nbytes)
        self.stream = cuda.Stream()
        print(f"✅ TensorRT engine loaded: {engine_path}")
        print(f"   Input: {self.input_name}, Shape: {input_shape}")
        print(f"   Output: {self.output_name}, Shape: {self.output_shape}")

    def detect(self, frame_nchw):
        np.copyto(self.h_input, frame_nchw.ravel())
        cuda.memcpy_htod_async(self.d_input, self.h_input, self.stream)
        bindings = [int(self.d_input), int(self.d_output)]
        self.context.execute_async_v2(bindings=bindings, stream_handle=self.stream.handle)
        cuda.memcpy_dtoh_async(self.h_output, self.d_output, self.stream)
        self.stream.synchronize()
        return self.h_output.reshape(self.output_shape)

    def release(self):
        try:
            self.d_input.free()
            self.d_output.free()
        except Exception as e:
            print(f"Error freeing CUDA memory: {e}")
        print("TensorRT resources released.")


# --- Main Function ---
def main():
    engine_path = "ultrafast_lane_detector.trt"
    video_path = "VIDEO/10.mp4"
    output_dir = None
    show_window = False

    if not os.path.exists(engine_path):
        print(f"Error: TensorRT engine file not found at {engine_path}")
        return
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    cfg = ModelConfig(MODEL_IMG_WIDTH, MODEL_IMG_HEIGHT, culane_row_anchor, griding_num=200, cls_num_per_lane=18)
    detector = TensorRTLaneDetector(engine_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    frame_count = 0
    total_latency = 0.0
    latencies = []
    fps_values = []

    if show_window:
        cv2.namedWindow("Benchmark - TRT (CUDA) + CPU PostProc", cv2.WINDOW_NORMAL)

    print(f"\nStarting benchmark for {os.path.basename(__file__)}...")
    overall_start_time = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video.")
            break

        start_time = time.perf_counter()

        input_tensor = preprocess_frame(frame, IMG_WIDTH, IMG_HEIGHT)
        output_tensor = detector.detect(input_tensor)
        lanes_points, lanes_detected = process_output(output_tensor, cfg)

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
                cv2.imshow("Benchmark - TRT (CUDA) + CPU PostProc", vis_frame)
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
        window_size = 30  # Adjust this value to change smoothing level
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
            plt.title(f"Smoothed Per-Frame Performance - TRT (CUDA) + CPU PostProc ({os.path.basename(video_path)})")
            lns = ln1 + ln2
            labs = [l.get_label() for l in lns]
            ax1.legend(lns, labs, loc='upper right')

            fig.tight_layout()

            # Save the plot
            plot_filename = f"smoothed_performance_chart_trt_cuda_{os.path.splitext(os.path.basename(video_path))[0]}_win{window_size}.png"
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