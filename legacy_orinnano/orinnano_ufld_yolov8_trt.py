import cv2
import numpy as np
import pycuda.driver as cuda
import tensorrt as trt
import scipy.special
import Jetson.GPIO as GPIO
import time

cuda.init()

IMG_WIDTH = 800
IMG_HEIGHT = 288

culane_row_anchor = [121, 131, 141, 150, 160, 170, 180, 189, 199,
                     209, 219, 228, 238, 248, 258, 267, 277, 287]

lane_colors = [
    (0, 0, 255),
    (0, 255, 0),
    (255, 0, 0),
    (0, 255, 255)
]

# ===== 點狀車道線顯示設定 =====
LANE_POINT_STEP = 1      # 每隔幾個點畫一個點（你現在用 1,1）
LANE_POINT_RADIUS = 1    # 點的半徑

# 每條車道至少要有幾個點才算偵測到（中間兩條）
MIN_POINTS_PER_LANE = 6
# 外側車道線門檻（最左 & 最右），較鬆，讓外側線不容易消失
MIN_POINTS_PER_OUTER_LANE = 3

# ===== Buzzer / GPIO 設定 =====
buzzer_pin = 7
GPIO.setmode(GPIO.BOARD)
GPIO.setup(buzzer_pin, GPIO.OUT, initial=GPIO.LOW)

frequency = 3000
delay = 1 / (2 * frequency)
buzzer_start_time = None
buzzer_duration = 2
buzzer_last_toggle = time.time()
buzzer_state = False

# ===== 全域狀態變數 =====
lane_departure_active = False
collision_warning_active = False
current_lane_boundaries = None
lane_offset_start_time = None
lane_offset_duration = 0
last_detected_objects_info = []

# 最右側車道線（index 3）的歷史資訊，用來做時間連續
prev_outer_right_lane_pts = None
outer_right_miss_count = 0
OUTER_RIGHT_MAX_MISS_FRAMES = 3  # 超過這麼多幀沒偵測到就讓線消失

# YOLO 只關心的 COCO 類別 (id -> name)
YOLO_RELEVANT_CLASSES = {
    0: "Person",  # COCO person
    2: "Car",     # COCO car
}

# 為不同類別設定信心度閾值
CONFIDENCE_THRESHOLDS = {
    "Car": 0.5,
    "Person": 0.25,
}

# 為不同類別設定距離警示像素高度閾值 (在 800x288 上)
DISTANCE_THRESHOLDS_RED_MIN_HEIGHT = {
    "Car": 60,
    "Person": 50,
}
DISTANCE_THRESHOLDS_YELLOW_MIN_HEIGHT = {
    "Car": 30,
    "Person": 25,
}

# 夜間增強用 CLAHE
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


# ===================== 基本工具函式 =====================

def beep_buzzer_non_blocking():
    global buzzer_start_time, buzzer_last_toggle, buzzer_state, buzzer_duration
    if buzzer_start_time is None:
        buzzer_start_time = time.time()

    current_time = time.time()
    if current_time - buzzer_start_time < buzzer_duration:
        if current_time - buzzer_last_toggle >= delay:
            buzzer_state = not buzzer_state
            buzzer_last_toggle = current_time
        GPIO.output(buzzer_pin, GPIO.HIGH if buzzer_state else GPIO.LOW)
    else:
        GPIO.output(buzzer_pin, GPIO.LOW)
        buzzer_start_time = None
        buzzer_state = False


def enhance_frame_if_dark(frame, brightness_thresh=60):
    """
    畫面平均亮度太低時，做簡單的夜間增強（CLAHE on V channel）。
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_brightness = gray.mean()
    if mean_brightness >= brightness_thresh:
        return frame

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v_eq = clahe.apply(v)
    hsv_eq = cv2.merge([h, s, v_eq])
    bgr_eq = cv2.cvtColor(hsv_eq, cv2.COLOR_HSV2BGR)
    return bgr_eq


# ===================== UFLD Lane Detector (TensorRT) =====================

class ModelConfig:
    def __init__(self, img_w, img_h, row_anchor, griding_num, cls_num_per_lane):
        self.img_w = img_w
        self.img_h = img_h
        self.row_anchor = row_anchor
        self.griding_num = griding_num
        self.cls_num_per_lane = cls_num_per_lane


class TensorRTLaneDetector:
    def __init__(self, engine_path, model_type="CULANE"):
        # 建立 CUDA context（YOLO 也共用這個 context）
        self.ctx = cuda.Device(0).make_context()
        self.TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.runtime = trt.Runtime(self.TRT_LOGGER)
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

        if model_type == "CULANE":
            self.net_input_w = IMG_WIDTH
            self.net_input_h = IMG_HEIGHT
            self.cfg_display = ModelConfig(IMG_WIDTH, IMG_HEIGHT,
                                           culane_row_anchor, 200, 18)
        else:
            raise ValueError("Unknown model type")

        # double buffer
        self.num_buf = 2
        self.h_inputs = [
            cuda.pagelocked_empty(
                (1, 3, self.net_input_h, self.net_input_w),
                np.float32,
                mem_flags=cuda.host_alloc_flags.PORTABLE
            )
            for _ in range(self.num_buf)
        ]
        self.d_inputs = [cuda.mem_alloc(buf.nbytes) for buf in self.h_inputs]

        # 假設輸出在 binding 1
        output_binding_index = self.engine.get_binding_index(
            self.engine.get_binding_name(1)
        )
        out_shape = tuple(self.engine.get_binding_shape(output_binding_index))
        self.h_output = cuda.pagelocked_empty(out_shape, dtype=np.float32)
        self.d_output = cuda.mem_alloc(self.h_output.nbytes)

        self.stream_h2d = cuda.Stream()
        self.stream_trt = cuda.Stream()

        self.next_buf = 0
        self.first_run = True

        try:
            self.ctx.push()
        except cuda.LogicError:
            pass

        print("✅ Lane TensorRT engine and GPU buffers ready.")

    def preprocess_to_host(self, frame, host_buffer):
        """
        純 CPU 前處理：resize + BGR->RGB + normalize
        """
        img = cv2.resize(frame, (self.net_input_w, self.net_input_h))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std

        chw = np.transpose(img, (2, 0, 1))
        host_buffer[0] = chw

    def detect(self, frame):
        buf_idx = self.next_buf
        prev_idx = 1 - buf_idx

        self.preprocess_to_host(frame, self.h_inputs[buf_idx])
        cuda.memcpy_htod_async(self.d_inputs[buf_idx],
                               self.h_inputs[buf_idx],
                               self.stream_h2d)

        result = None
        if not self.first_run:
            bindings = [int(self.d_inputs[prev_idx]), int(self.d_output)]
            self.context.execute_async_v2(
                bindings=bindings,
                stream_handle=self.stream_trt.handle
            )
            cuda.memcpy_dtoh_async(self.h_output,
                                   self.d_output,
                                   self.stream_trt)
            self.stream_trt.synchronize()
            result = self.h_output.copy()
        else:
            self.first_run = False

        self.stream_h2d.synchronize()
        self.next_buf = prev_idx
        return result

    def release_context(self):
        try:
            self.ctx.pop()
        except Exception:
            pass

    def process_output(self, output, cfg, frame_h_orig, frame_w_orig):
        """
        UFLD 輸出後處理，轉成每條車道上的一串點。
        外側車道用較低門檻，讓最右邊線比較不容易消失。
        """
        processed_output = output[0]
        processed_output = processed_output[:, ::-1, :]

        prob = scipy.special.softmax(processed_output[:-1, :, :], axis=0)
        idx = np.arange(cfg.griding_num) + 1
        idx = idx.reshape(-1, 1, 1)
        loc = np.sum(prob * idx, axis=0)

        argmax_out = np.argmax(processed_output, axis=0)
        loc[argmax_out == cfg.griding_num] = 0

        conceptual_width_for_grid = 1640
        col_sample = np.linspace(0,
                                 conceptual_width_for_grid - 1,
                                 cfg.griding_num)
        col_sample_w = col_sample[1] - col_sample[0]

        lanes_points = []
        lanes_detected = []
        max_lanes = loc.shape[1]

        for lane_num in range(max_lanes):
            lane_points_for_this_lane = []
            num_valid_pos = np.sum(loc[:, lane_num] != 0)

            # 中間 (1,2) 用嚴格門檻；外側 (0,3) 用較鬆門檻
            if lane_num in (1, 2):
                min_points = MIN_POINTS_PER_LANE
            else:
                min_points = MIN_POINTS_PER_OUTER_LANE

            if num_valid_pos >= min_points:
                lanes_detected.append(True)
                for point_num in range(loc.shape[0]):
                    if loc[point_num, lane_num] > 0:
                        raw_x = loc[point_num, lane_num] * col_sample_w
                        x = int(raw_x *
                                (cfg.img_w / conceptual_width_for_grid))
                        y = int(cfg.img_h *
                                (cfg.row_anchor[cfg.cls_num_per_lane - 1 -
                                                point_num] / 288.0))
                        lane_points_for_this_lane.append((x, y))
            else:
                lanes_detected.append(False)
            lanes_points.append(lane_points_for_this_lane)

        return lanes_points, np.array(lanes_detected)

    @staticmethod
    def smooth_lane_points(lane_points_list_of_tuples, window_size=3):
        """
        簡單移動平均，減少雜訊但保留彎度。
        """
        if (not lane_points_list_of_tuples or
                len(lane_points_list_of_tuples) < window_size):
            return np.array(lane_points_list_of_tuples, dtype=np.int32)

        points_arr = np.array(lane_points_list_of_tuples, dtype=np.float32)
        x_coords = points_arr[:, 0]
        x_smooth = np.convolve(x_coords,
                               np.ones(window_size) / window_size,
                               mode="valid")

        if len(x_smooth) > 0:
            start_idx = (window_size - 1) // 2
            end_idx = start_idx + len(x_smooth)
            if end_idx <= len(points_arr):
                y_coords_trimmed = points_arr[start_idx:end_idx, 1]
                smoothed_points = np.array(
                    [(int(sx), int(sy))
                     for sx, sy in zip(x_smooth, y_coords_trimmed)],
                    dtype=np.int32,
                )
            else:
                return np.array(lane_points_list_of_tuples, dtype=np.int32)
            return smoothed_points
        return np.array(lane_points_list_of_tuples, dtype=np.int32)

    @staticmethod
    def extend_lane_bottom(points, extra_len=40):
        """
        根據最後兩個點的方向，往下延長一小段。
        讓點列看起來更長，但不破壞原本的彎度。
        """
        if points is None or len(points) < 2:
            return np.array(points, dtype=np.int32)

        pts = np.array(points, dtype=np.float32)
        p1, p2 = pts[-2], pts[-1]
        direction = p2 - p1
        length = np.linalg.norm(direction)
        if length < 1e-3:
            return pts.astype(np.int32)

        dir_unit = direction / length
        new_p = p2 + dir_unit * extra_len
        new_p[0] = np.clip(new_p[0], 0, IMG_WIDTH - 1)
        new_p[1] = np.clip(new_p[1], 0, IMG_HEIGHT - 1)

        pts_ext = np.vstack([pts, new_p])
        return pts_ext.astype(np.int32)

    @staticmethod
    def fit_lane_poly(points, num_samples=40,
                      degree=2,
                      extend_bottom_px=0,
                      extend_top_px=0,
                      clamp_x_margin=None):
        """
        多項式 x=f(y) 平滑，用來計算車道寬 & 偏移（畫圖不一定用這個）。
        """
        if points is None or len(points) < 3:
            return np.array(points, dtype=np.int32)

        pts = np.array(points, dtype=np.float32)
        xs = pts[:, 0]
        ys = pts[:, 1]

        try:
            poly = np.polyfit(ys, xs, deg=degree)
        except np.linalg.LinAlgError:
            return pts.astype(np.int32)

        y_min = max(0, ys.min() - extend_top_px)
        y_max = min(IMG_HEIGHT - 1, ys.max() + extend_bottom_px)

        y_new = np.linspace(y_min, y_max, num_samples)
        x_new = np.polyval(poly, y_new)

        if clamp_x_margin is not None:
            x_min = xs.min() - clamp_x_margin
            x_max = xs.max() + clamp_x_margin
            x_new = np.clip(x_new, x_min, x_max)

        new_pts = np.stack([x_new, y_new], axis=1)
        return new_pts.astype(np.int32)

    @staticmethod
    def draw_lanes(input_img, lanes_points_list_of_lists, lanes_detected,
                   cfg, draw_points=True):
        """
        畫車道線 + 計算車道寬度 + 偏移警示。
        視覺呈現改成「一顆一顆點」。
        """
        global lane_offset_start_time, lane_offset_duration
        global current_lane_boundaries, lane_departure_active
        global prev_outer_right_lane_pts, outer_right_miss_count

        vis = cv2.resize(input_img, (cfg.img_w, cfg.img_h),
                         interpolation=cv2.INTER_AREA)
        lane_departure_active = False
        current_lane_boundaries = None

        # ---- 先用中間兩條車道做偏移 + 車道寬判斷（與畫圖無關，只算數據） ----
        valid_lane_indices = [
            i for i, detected in enumerate(lanes_detected)
            if detected and len(lanes_points_list_of_lists[i]) > 1
        ]

        pts1_orig_list = None
        pts2_orig_list = None

        # 假設 lane 1,2 為本車左右車道
        if 1 in valid_lane_indices and 2 in valid_lane_indices:
            pts1_orig_list = lanes_points_list_of_lists[1]
            pts2_orig_list = lanes_points_list_of_lists[2]

        if pts1_orig_list and pts2_orig_list:
            pts1_np_raw = TensorRTLaneDetector.smooth_lane_points(
                pts1_orig_list, window_size=3)
            pts2_np_raw = TensorRTLaneDetector.smooth_lane_points(
                pts2_orig_list, window_size=3)

            pts1_np = TensorRTLaneDetector.fit_lane_poly(
                pts1_np_raw,
                degree=2,
                extend_bottom_px=0,
                extend_top_px=0,
                clamp_x_margin=20,
            )
            pts2_np = TensorRTLaneDetector.fit_lane_poly(
                pts2_np_raw,
                degree=2,
                extend_bottom_px=0,
                extend_top_px=0,
                clamp_x_margin=20,
            )

            if (pts1_np.size > 1 and pts2_np.size > 1 and
                    pts1_np.ndim == 2 and pts2_np.ndim == 2):

                img_center_x = cfg.img_w // 2

                avg_x1 = np.mean(pts1_np[:, 0]) if len(pts1_np) > 0 else -1
                avg_x2 = np.mean(pts2_np[:, 0]) if len(pts2_np) > 0 else -1

                if avg_x1 != -1 and avg_x2 != -1:
                    # 確保 pts1 是左、pts2 是右
                    if avg_x1 > avg_x2:
                        pts1_np, pts2_np = pts2_np, pts1_np
                        avg_x1, avg_x2 = avg_x2, avg_x1

                    min_common_len = min(len(pts1_np), len(pts2_np))
                    if min_common_len > 0:
                        lane_width_estimates = [
                            abs(pts1_np[i][0] - pts2_np[i][0])
                            for i in range(min_common_len)
                        ]
                        if lane_width_estimates:
                            lane_width = np.mean(lane_width_estimates)

                            # ===== 車道合理性檢查 =====
                            bottom_y1 = pts1_np[:, 1].max()
                            bottom_y2 = pts2_np[:, 1].max()
                            min_bottom_y = cfg.img_h * 0.6  # 底部 40% 內才算合理

                            lane_width_min = cfg.img_w * 0.2
                            lane_width_max = cfg.img_w * 0.9

                            lane_valid = True
                            if bottom_y1 < min_bottom_y or bottom_y2 < min_bottom_y:
                                lane_valid = False
                            if not (lane_width_min <= lane_width <= lane_width_max):
                                lane_valid = False

                            if lane_valid:
                                current_lane_boundaries = (int(avg_x1),
                                                           int(avg_x2))

                                # 安全區域改用「車道寬比例」，自動適應窄/寬車道
                                safe_zone_left_boundary = avg_x1 + lane_width * 0.20
                                safe_zone_right_boundary = avg_x2 - lane_width * 0.20

                                if (img_center_x < safe_zone_left_boundary or
                                        img_center_x > safe_zone_right_boundary):
                                    if lane_offset_start_time is None:
                                        lane_offset_start_time = time.time()
                                    lane_offset_duration = (time.time() -
                                                            lane_offset_start_time)
                                    if lane_offset_duration > 0.3:
                                        lane_departure_active = True
                                else:
                                    lane_offset_start_time = None
                                    lane_offset_duration = 0
                            else:
                                current_lane_boundaries = None
                                lane_offset_start_time = None
                                lane_offset_duration = 0
                        else:
                            current_lane_boundaries = None
                            lane_offset_start_time = None
                            lane_offset_duration = 0
                    else:
                        current_lane_boundaries = None
                        lane_offset_start_time = None
                        lane_offset_duration = 0
                else:
                    current_lane_boundaries = None
                    lane_offset_start_time = None
                    lane_offset_duration = 0
            else:
                current_lane_boundaries = None
                lane_offset_start_time = None
                lane_offset_duration = 0
        else:
            current_lane_boundaries = None
            lane_offset_start_time = None
            lane_offset_duration = 0

        if lane_departure_active:
            cv2.putText(
                vis,
                "Lane Departure!",
                (cfg.img_w // 2 - 150, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        # ---- 畫出所有車道線（點狀） ----
        if draw_points:
            for i, current_lane_pts_list in enumerate(
                    lanes_points_list_of_lists):

                pts_to_draw = None

                # === 最右側車道線（index 3）：有歷史、避免閃爍 ===
                if i == 3:
                    if lanes_detected[i] and len(current_lane_pts_list) >= 2:
                        outer_right_miss_count = 0
                        pts_arr_smoothed = TensorRTLaneDetector.smooth_lane_points(
                            current_lane_pts_list, window_size=3)
                        # 稍微延伸一點，但不要太長
                        pts_to_draw = TensorRTLaneDetector.extend_lane_bottom(
                            pts_arr_smoothed, extra_len=25)
                        prev_outer_right_lane_pts = pts_to_draw.copy()
                    else:
                        outer_right_miss_count += 1
                        if (prev_outer_right_lane_pts is not None and
                                outer_right_miss_count <= OUTER_RIGHT_MAX_MISS_FRAMES):
                            pts_to_draw = prev_outer_right_lane_pts.copy()
                        else:
                            pts_to_draw = None

                else:
                    # 其它車道，沒偵測到就不畫
                    if not lanes_detected[i] or len(current_lane_pts_list) < 2:
                        continue

                    pts_arr_smoothed = TensorRTLaneDetector.smooth_lane_points(
                        current_lane_pts_list, window_size=3)

                    if i in (1, 2):
                        # 中間兩條：不要再往下延伸，避免超過車道邊界
                        pts_to_draw = pts_arr_smoothed
                    elif i == 0:
                        # 最左側：也不延伸，只畫偵測到的點
                        pts_to_draw = pts_arr_smoothed
                    else:
                        # 其它（如果未來有多出的 lane index）目前也不延伸
                        pts_to_draw = pts_arr_smoothed


                if pts_to_draw is not None and pts_to_draw.shape[0] >= 2:
                    color = lane_colors[i % len(lane_colors)]
                    if lane_departure_active and (i == 1 or i == 2):
                        color = (0, 0, 255)

                    # 只畫點，不畫線
                    for idx in range(0, pts_to_draw.shape[0], LANE_POINT_STEP):
                        x, y = int(pts_to_draw[idx, 0]), int(pts_to_draw[idx, 1])
                        cv2.circle(
                            vis,
                            (x, y),
                            LANE_POINT_RADIUS,
                            color,
                            thickness=-1,
                            lineType=cv2.LINE_AA,
                        )

        return vis


# ===================== YOLOv8 TensorRT Detector =====================

class TensorRTYoloDetector:
    """
    YOLOv8 TensorRT：輸出 shape (1, 84, 8400) 或 (1, 8400, 84)
    """

    def __init__(self, engine_path,
                 input_w=640, input_h=640,
                 conf_thresh=0.25, iou_thresh=0.5):
        # 不另外建立 context，沿用 TensorRTLaneDetector 已 push 的 context
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

        self.input_w = input_w
        self.input_h = input_h
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh

        # 綁定 index（trtexec / ultralytics 通常是 0 input, 1 output）
        self.input_index = 0
        self.output_index = 1

        in_shape = list(self.engine.get_binding_shape(self.input_index))
        if -1 in in_shape:
            self.context.set_binding_shape(self.input_index,
                                           (1, 3,
                                            self.input_h, self.input_w))
            in_shape = list(
                self.context.get_binding_shape(self.input_index)
            )

        self.batch_size = in_shape[0]
        in_size = int(np.prod(in_shape))
        self.h_input = cuda.pagelocked_empty(in_size, dtype=np.float32)
        self.d_input = cuda.mem_alloc(self.h_input.nbytes)

        out_shape = list(self.engine.get_binding_shape(self.output_index))
        if -1 in out_shape:
            out_shape = list(
                self.context.get_binding_shape(self.output_index)
            )
        self.output_shape = tuple(out_shape)
        out_size = int(np.prod(self.output_shape))
        self.h_output = cuda.pagelocked_empty(out_size, dtype=np.float32)
        self.d_output = cuda.mem_alloc(self.h_output.nbytes)

        self.stream = cuda.Stream()

        # 自動決定類別數：channel - 4
        if len(self.output_shape) == 3:
            c = self.output_shape[1]
            self.num_classes = c - 4
        else:
            self.num_classes = 80  # fallback

        print("✅ YOLO TensorRT engine and GPU buffers ready. Output shape:",
              self.output_shape)

    def release_context(self):
        # 這裡不 pop context，交給 lane detector 處理全域 context
        pass

    @staticmethod
    def _iou(box, boxes):
        """
        box: (4,)  xyxy
        boxes: (N,4)
        """
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])

        inter_w = np.maximum(0.0, x2 - x1)
        inter_h = np.maximum(0.0, y2 - y1)
        inter_area = inter_w * inter_h

        area1 = (box[2] - box[0]) * (box[3] - box[1])
        area2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

        union = area1 + area2 - inter_area
        iou = inter_area / np.maximum(union, 1e-6)
        return iou

    def _nms(self, boxes, scores, class_ids, iou_thresh):
        """
        簡單 per-class NMS。
        boxes: (N,4) xyxy
        """
        keep_indices = []

        unique_classes = np.unique(class_ids)
        for cls in unique_classes:
            idxs = np.where(class_ids == cls)[0]
            if idxs.size == 0:
                continue

            cls_boxes = boxes[idxs]
            cls_scores = scores[idxs]

            order = cls_scores.argsort()[::-1]
            while order.size > 0:
                i = order[0]
                keep_indices.append(idxs[i])

                if order.size == 1:
                    break

                rest = order[1:]
                ious = self._iou(cls_boxes[i], cls_boxes[rest])
                rest = rest[ious <= iou_thresh]
                order = rest

        return np.array(keep_indices, dtype=np.int32)

    def detect(self, frame_bgr):
        """
        回傳:
          boxes_xyxy: (N,4)
          scores: (N,)
          class_ids: (N,)
        座標已經縮放回原圖大小。
        """
        img_h, img_w = frame_bgr.shape[:2]

        # --- Preprocess ---
        img = cv2.resize(frame_bgr, (self.input_w, self.input_h))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # CHW
        img = np.expand_dims(img, 0)        # NCHW

        np.copyto(self.h_input, img.ravel())
        cuda.memcpy_htod_async(self.d_input, self.h_input, self.stream)

        # 推論
        bindings = [int(self.d_input), int(self.d_output)]
        self.context.execute_async_v2(bindings=bindings,
                                      stream_handle=self.stream.handle)
        cuda.memcpy_dtoh_async(self.h_output,
                               self.d_output,
                               self.stream)
        self.stream.synchronize()

        # --- Postprocess ---
        output = self.h_output.reshape(self.output_shape)

        # 期望 (1, C, N) 或 (1, N, C)
        if output.ndim == 3:
            preds = np.squeeze(output, axis=0)  # (C, N) or (N, C)
            if preds.shape[0] == self.num_classes + 4:
                preds = preds.transpose(1, 0)    # (N, C)
            elif preds.shape[1] == self.num_classes + 4:
                pass
            else:
                return (np.empty((0, 4), dtype=np.float32),
                        np.empty((0,), dtype=np.float32),
                        np.empty((0,), dtype=np.int32))
        else:
            return (np.empty((0, 4), dtype=np.float32),
                    np.empty((0,), dtype=np.float32),
                    np.empty((0,), dtype=np.int32))

        if preds.shape[1] < 5:
            return (np.empty((0, 4), dtype=np.float32),
                    np.empty((0,), dtype=np.float32),
                    np.empty((0,), dtype=np.int32))

        boxes = preds[:, :4]
        cls_scores = preds[:, 4:]

        class_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(cls_scores.shape[0]), class_ids]

        keep = scores > self.conf_thresh
        if not np.any(keep):
            return (np.empty((0, 4), dtype=np.float32),
                    np.empty((0,), dtype=np.float32),
                    np.empty((0,), dtype=np.int32))

        boxes = boxes[keep]
        scores = scores[keep]
        class_ids = class_ids[keep]

        # xywh -> 原圖 xyxy
        input_shape = np.array([self.input_w, self.input_h,
                                self.input_w, self.input_h],
                               dtype=np.float32)
        boxes = boxes / input_shape
        boxes = boxes * np.array([img_w, img_h, img_w, img_h],
                                 dtype=np.float32)

        x_c, y_c, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = x_c - w / 2
        y1 = y_c - h / 2
        x2 = x_c + w / 2
        y2 = y_c + h / 2
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

        if boxes_xyxy.shape[0] > 0:
            keep_idx = self._nms(boxes_xyxy, scores, class_ids,
                                 self.iou_thresh)
            boxes_xyxy = boxes_xyxy[keep_idx]
            scores = scores[keep_idx]
            class_ids = class_ids[keep_idx]

        return boxes_xyxy, scores, class_ids


# ===================== 物件偵測 + 警示邏輯 =====================

def detect_objects(input_frame_for_obj_detection, yolo_detector):
    """
    利用 YOLO + 當前 UFLD lane 的資訊，
    更新 last_detected_objects_info 與 collision_warning_active。
    只在本車車道範圍內的 Car / Person 會觸發警示。
    """
    global collision_warning_active, current_lane_boundaries
    global last_detected_objects_info

    last_detected_objects_info.clear()
    current_cycle_collision_warning = False

    frame_h, frame_w = input_frame_for_obj_detection.shape[:2]

    if yolo_detector is None:
        collision_warning_active = False
        return

    boxes_xyxy, scores, class_ids = yolo_detector.detect(
        input_frame_for_obj_detection
    )

    if current_lane_boundaries is None:
        collision_warning_active = False
        return

    lane_left_x, lane_right_x = current_lane_boundaries
    if lane_left_x > lane_right_x:
        lane_left_x, lane_right_x = lane_right_x, lane_left_x

    for box, score, cls_id in zip(boxes_xyxy, scores, class_ids):
        class_name = YOLO_RELEVANT_CLASSES.get(int(cls_id))
        if class_name is None:
            continue

        confidence_threshold_for_class = CONFIDENCE_THRESHOLDS.get(
            class_name, 0.5
        )
        if score < confidence_threshold_for_class:
            continue

        x1, y1, x2, y2 = box
        x1 = int(max(0, min(frame_w - 1, x1)))
        y1 = int(max(0, min(frame_h - 1, y1)))
        x2 = int(max(0, min(frame_w - 1, x2)))
        y2 = int(max(0, min(frame_h - 1, y2)))

        obj_center_x = (x1 + x2) / 2.0

        # 只管「在我們車道上的」物件
        if lane_left_x <= obj_center_x <= lane_right_x:
            obj_height = y2 - y1
            obj_color = (0, 255, 0)

            red_threshold = DISTANCE_THRESHOLDS_RED_MIN_HEIGHT.get(
                class_name, 60
            )
            yellow_threshold = \
                DISTANCE_THRESHOLDS_YELLOW_MIN_HEIGHT.get(
                    class_name, 30
                )

            if obj_height > red_threshold:
                obj_color = (0, 0, 255)  # 紅色警示
                current_cycle_collision_warning = True
            elif obj_height > yellow_threshold:
                obj_color = (0, 255, 255)  # 黃色警示

            last_detected_objects_info.append(
                {
                    "box": (x1, y1, x2, y2),
                    "label": class_name,
                    "color": obj_color,
                }
            )

    collision_warning_active = current_cycle_collision_warning


# ===================== 清理 =====================

def cleanup():
    GPIO.output(buzzer_pin, GPIO.LOW)
    GPIO.cleanup()
    print("GPIO cleaned up.")


# ===================== 主流程：讀取 VIDEO/10.mp4 =====================

def main():
    global lane_departure_active, collision_warning_active
    global buzzer_start_time, buzzer_state, last_detected_objects_info

    lane_engine_path = "ultrafast_lane_detector.trt"
    yolo_engine_path = "yolov8n_fp16.engine"
    video_path = "VIDEO/10.mp4"

    try:
        lane_detector = TensorRTLaneDetector(lane_engine_path,
                                             model_type="CULANE")
    except Exception as e:
        print(f"Failed to initialize TensorRTLaneDetector: {e}")
        return

    try:
        yolo_detector = TensorRTYoloDetector(yolo_engine_path)
    except Exception as e:
        print(f"⚠️ Failed to initialize YOLO TensorRT detector: {e}")
        yolo_detector = None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"🚨 Error: Cannot open video file: {video_path}")
        if lane_detector:
            lane_detector.release_context()
        if yolo_detector:
            yolo_detector.release_context()
        return

    cv2.namedWindow("Detected lanes and Objects", cv2.WINDOW_NORMAL)

    # prime frame
    ret, prime_frame = cap.read()
    if not ret or prime_frame is None:
        print("🚨 Error: Cannot read first frame from video. Exiting.")
        cap.release()
        if lane_detector:
            lane_detector.release_context()
        if yolo_detector:
            yolo_detector.release_context()
        cleanup()
        return

    prime_frame = enhance_frame_if_dark(prime_frame)
    _ = lane_detector.detect(prime_frame)

    GPIO.output(buzzer_pin, GPIO.LOW)
    buzzer_start_time = None
    buzzer_state = False
    prev_overall_warning_state = False
    object_detection_skip_frames = 3  # 每 N 幀做一次 YOLO
    frame_counter = 0
    prev_fps_time = time.time()

    try:
        while True:
            ret, original_frame_from_video = cap.read()
            if not ret or original_frame_from_video is None:
                print("End of video or cannot read frame.")
                break

            frame_for_processing = enhance_frame_if_dark(
                original_frame_from_video
            )

            now_fps_time = time.time()
            fps = (1.0 / (now_fps_time - prev_fps_time)
                   if (now_fps_time - prev_fps_time) > 0 else 0)
            prev_fps_time = now_fps_time

            lane_model_output = lane_detector.detect(
                frame_for_processing.copy()
            )

            if lane_model_output is None:
                vis_image = cv2.resize(frame_for_processing,
                                       (IMG_WIDTH, IMG_HEIGHT))
            else:
                lanes_pts_lists, lanes_detected_mask = \
                    lane_detector.process_output(
                        lane_model_output,
                        lane_detector.cfg_display,
                        frame_for_processing.shape[0],
                        frame_for_processing.shape[1],
                    )
                vis_image = lane_detector.draw_lanes(
                    frame_for_processing.copy(),
                    lanes_pts_lists,
                    lanes_detected_mask,
                    lane_detector.cfg_display,
                )

            # 給 YOLO 用的「乾淨畫面」（沒有畫點），大小一樣 800x288
            clean_for_yolo = cv2.resize(frame_for_processing,
                                        (IMG_WIDTH, IMG_HEIGHT))

            # 物件偵測
            if yolo_detector and frame_counter % object_detection_skip_frames == 0:
                detect_objects(clean_for_yolo, yolo_detector)
            elif not yolo_detector:
                collision_warning_active = False

            # 畫出偵測到的物件
            for obj_info in last_detected_objects_info:
                box = obj_info["box"]
                label = obj_info["label"]
                color = obj_info["color"]
                cv2.rectangle(vis_image,
                              (box[0], box[1]), (box[2], box[3]),
                              color, 2)
                y_text = box[1] - 10 if box[1] - 10 > 10 else box[1] + 15
                cv2.putText(
                    vis_image,
                    label,
                    (box[0], y_text),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

            if collision_warning_active:
                cv2.putText(
                    vis_image,
                    "Attention!!",
                    (50, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            current_overall_warning_state = (
                lane_departure_active or collision_warning_active
            )
            if current_overall_warning_state:
                if not prev_overall_warning_state:
                    buzzer_start_time = None
                beep_buzzer_non_blocking()
            else:
                if prev_overall_warning_state:
                    GPIO.output(buzzer_pin, GPIO.LOW)
                    buzzer_start_time = None
                    buzzer_state = False
            prev_overall_warning_state = current_overall_warning_state

            # 如需要 FPS 顯示可打開
            # cv2.putText(vis_image, f"FPS:{fps:.1f}", (10, 30),
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.imshow("Detected lanes and Objects", vis_image)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            frame_counter += 1
    finally:
        print("Releasing resources...")
        cap.release()
        if lane_detector:
            lane_detector.release_context()
        if yolo_detector:
            yolo_detector.release_context()
        cleanup()
        cv2.destroyAllWindows()
        print("Done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"An error occurred in main: {e}")
        import traceback
        traceback.print_exc()
    finally:
        try:
            GPIO.cleanup()
        except Exception:
            pass
