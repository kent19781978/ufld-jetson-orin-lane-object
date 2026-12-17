#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
UFLDv2 (ResNet-34, TensorRT) + YOLOv8 (TensorRT) + Jetson GPIO 蜂鳴器

解你提到的 2 個小問題：
1) 畫面「很扁」：因為 UFLDv2 官方 demo 是在 ROI (1600x320) 上推論/顯示，ROI 高度本來就很小。
   本版提供 --display full，把 ROI 的 lane/box 映射回原始相機畫面顯示（不會扁）。
2) FPS 想到 ~30：同時 lane+YOLO 每幀跑在 Jetson 上很常落在 10~20fps。
   最實用做法：YOLO 每 N 幀跑一次（預設 N=2），lane 每幀跑；通常 FPS 可大幅提升且畫面仍實用。

建議效能設定：
- sudo nvpmodel -m 0
- sudo jetson_clocks
- YOLO engine 用 FP16：
    /usr/src/tensorrt/bin/trtexec --onnx=yolov8n.onnx --saveEngine=yolov8n_fp16.engine --fp16

執行：
python3 ufldv2_r34_trt_cam_with_yolov8_v3.py \
  --lane_config configs/culane_res34.py \
  --lane_engine weights/culane_res34.engine \
  --yolo_engine yolov8n_fp16.engine \
  --display full \
  --yolo_every 2
"""

import os
import sys
import time
import gc
import argparse
from typing import Tuple, List

import cv2
import numpy as np
import tensorrt as trt
import torch

import pycuda.driver as cuda
import pycuda.autoinit  # 自動 CUDA context

import Jetson.GPIO as GPIO

# --- UFLDv2 repo import ---
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(THIS_DIR)
sys.path.append(os.path.join(THIS_DIR, ".."))
from utils.config import Config  # noqa: E402


# ---------------------
# ROI 幾何（沿用官方 trt_infer.py）
# ---------------------
ROI_RESIZE_W = 1600
ROI_RESIZE_H = 903
ROI_CROP_Y0 = 380
ROI_CROP_Y1 = 700  # exclusive
ROI_W = 1600
ROI_H = 320


# ---------------------
# GPIO / 蜂鳴器
# ---------------------
buzzer_pin = 7
GPIO.setmode(GPIO.BOARD)
GPIO.setup(buzzer_pin, GPIO.OUT)

frequency = 3000
delay = 1 / (2 * frequency)
buzzer_start_time = None
buzzer_duration = 2
buzzer_last_toggle = time.time()
buzzer_state = False

warning_active = False
current_lane_boundaries = None  # (left,right) in ROI coordinates (1600x320)


def beep_buzzer_non_blocking():
    global buzzer_start_time, buzzer_last_toggle, buzzer_state
    if buzzer_start_time is None:
        buzzer_start_time = time.time()

    now = time.time()
    if now - buzzer_start_time < buzzer_duration:
        if now - buzzer_last_toggle >= delay:
            buzzer_state = not buzzer_state
            buzzer_last_toggle = now
        GPIO.output(buzzer_pin, GPIO.HIGH if buzzer_state else GPIO.LOW)
    else:
        GPIO.output(buzzer_pin, GPIO.LOW)
        buzzer_start_time = None
        buzzer_state = False


# ---------------------
# letterbox（YOLO 常用）
# ---------------------
def letterbox(im, new_shape=(640, 640), color=(114, 114, 114), auto=False, scaleFill=False, scaleup=True, stride=32):
    shape = im.shape[:2]  # (h,w)
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:
        r = min(r, 1.0)

    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))  # (w,h)
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]

    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    elif scaleFill:
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        r = (new_shape[1] / shape[1], new_shape[0] / shape[0])

    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    return im, (r, r), (left, top)


def nms_boxes(boxes, scores, iou_thres=0.45):
    if boxes.size == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        inds = np.where(ovr <= iou_thres)[0]
        order = order[inds + 1]
    return keep


# ---------------------
# TRT runner base
# ---------------------
class TRTRunner:
    def __init__(self, engine_path: str, logger_level=trt.Logger.ERROR, print_bindings=True):
        self.logger = trt.Logger(logger_level)
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

        self.inputs = []
        self.outputs = []
        self.allocations = []

        for i in range(self.engine.num_bindings):
            is_input = self.engine.binding_is_input(i)
            name = self.engine.get_binding_name(i)
            dtype = self.engine.get_binding_dtype(i)
            shape = self.engine.get_binding_shape(i)

            size = np.dtype(trt.nptype(dtype)).itemsize
            for s in shape:
                size *= int(s)
            allocation = cuda.mem_alloc(int(size))

            b = {
                "index": i,
                "name": name,
                "dtype": np.dtype(trt.nptype(dtype)),
                "shape": list(shape),
                "allocation": allocation,
            }
            self.allocations.append(allocation)
            if is_input:
                self.inputs.append(b)
            else:
                self.outputs.append(b)

        if print_bindings:
            print(f"=== TensorRT bindings ({os.path.basename(engine_path)}) ===")
            for b in self.inputs:
                print("IN ", b["name"], b["shape"], b["dtype"])
            for b in self.outputs:
                print("OUT", b["name"], b["shape"], b["dtype"])
            print("====================================")

    def infer(self, input_np: np.ndarray) -> List[np.ndarray]:
        exp_dtype = self.inputs[0]["dtype"]
        if input_np.dtype != exp_dtype:
            input_np = input_np.astype(exp_dtype, copy=False)

        cuda.memcpy_htod(self.inputs[0]["allocation"], input_np)
        self.context.execute_v2(self.allocations)

        outs = []
        for out in self.outputs:
            arr = np.zeros(out["shape"], dtype=out["dtype"])
            cuda.memcpy_dtoh(arr, out["allocation"])
            outs.append(arr)
        return outs

    def close(self):
        try:
            for b in self.inputs + self.outputs:
                try:
                    b["allocation"].free()
                except Exception:
                    pass
        except Exception:
            pass
        self.context = None
        self.engine = None
        gc.collect()


# ---------------------
# UFLDv2 lane TRT
# ---------------------
class UFLDv2LaneTRT:
    def __init__(self, engine_path: str, config_path: str, print_bindings=True):
        self.runner = TRTRunner(engine_path, logger_level=trt.Logger.ERROR, print_bindings=print_bindings)
        cfg = Config.fromfile(config_path)

        self.input_width = cfg.train_width
        self.input_height = cfg.train_height
        self.cut_height = int(cfg.train_height * (1 - cfg.crop_ratio))

        self.num_row = cfg.num_row
        self.num_col = cfg.num_col
        self.row_anchor = np.linspace(0.42, 1, self.num_row)
        self.col_anchor = np.linspace(0, 1, self.num_col)

        self.ori_img_w, self.ori_img_h = (ROI_W, ROI_H)

    def _pred2coords(self, preds: dict):
        batch_size, num_grid_row, num_cls_row, num_lane_row = preds['loc_row'].shape
        _, num_grid_col, num_cls_col, num_lane_col = preds['loc_col'].shape

        max_indices_row = preds['loc_row'].argmax(1)
        valid_row = preds['exist_row'].argmax(1)
        max_indices_col = preds['loc_col'].argmax(1)
        valid_col = preds['exist_col'].argmax(1)

        coords = []
        row_lane_idx = [1, 2]
        col_lane_idx = [0, 3]

        for i in row_lane_idx:
            tmp = []
            if valid_row[0, :, i].sum() > num_cls_row / 2:
                for k in range(valid_row.shape[1]):
                    if valid_row[0, k, i]:
                        all_ind = torch.tensor(list(range(
                            max(0, max_indices_row[0, k, i] - self.input_width),
                            min(num_grid_row - 1, max_indices_row[0, k, i] + self.input_width) + 1
                        )))
                        out_tmp = (preds['loc_row'][0, all_ind, k, i].softmax(0) * all_ind.float()).sum() + 0.5
                        out_tmp = out_tmp / (num_grid_row - 1) * self.ori_img_w
                        tmp.append((int(out_tmp), int(self.row_anchor[k] * self.ori_img_h)))
            coords.append(tmp)

        for i in col_lane_idx:
            tmp = []
            if valid_col[0, :, i].sum() > num_cls_col / 4:
                for k in range(valid_col.shape[1]):
                    if valid_col[0, k, i]:
                        all_ind = torch.tensor(list(range(
                            max(0, max_indices_col[0, k, i] - self.input_width),
                            min(num_grid_col - 1, max_indices_col[0, k, i] + self.input_width) + 1
                        )))
                        out_tmp = (preds['loc_col'][0, all_ind, k, i].softmax(0) * all_ind.float()).sum() + 0.5
                        out_tmp = out_tmp / (num_grid_col - 1) * self.ori_img_h
                        tmp.append((int(self.col_anchor[k] * self.ori_img_w), int(out_tmp)))
            coords.append(tmp)

        return coords

    def infer(self, roi_1600x320_bgr: np.ndarray):
        im0 = roi_1600x320_bgr.copy()

        img = roi_1600x320_bgr[self.cut_height:, :, :]
        img = cv2.resize(img, (self.input_width, self.input_height), cv2.INTER_CUBIC)
        img = img.astype(np.float32) / 255.0
        inp = np.transpose(np.float32(img[:, :, :, np.newaxis]), (3, 2, 0, 1))
        inp = np.ascontiguousarray(inp)

        outs = self.runner.infer(inp)

        preds = {}
        for out_arr, out_meta in zip(outs, self.runner.outputs):
            preds[out_meta["name"]] = torch.tensor(out_arr)

        coords = self._pred2coords(preds)
        return im0, coords

    def close(self):
        self.runner.close()


# ---------------------
# YOLOv8 TRT
# ---------------------
class YOLOv8TRT:
    def __init__(self, engine_path: str, imgsz=640, conf_thres=0.25, iou_thres=0.45, print_bindings=True):
        self.runner = TRTRunner(engine_path, logger_level=trt.Logger.ERROR, print_bindings=print_bindings)
        self.imgsz = imgsz
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

        in_shape = self.runner.inputs[0]["shape"]
        if len(in_shape) == 4:
            self.imgsz = int(in_shape[-1])

    def preprocess(self, bgr: np.ndarray):
        img, ratio, (dw, dh) = letterbox(bgr, new_shape=(self.imgsz, self.imgsz), auto=False)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(img_rgb, (2, 0, 1))[None, ...]
        inp = np.ascontiguousarray(inp, dtype=np.float32)
        return inp, ratio, (dw, dh)

    def postprocess(self, preds: np.ndarray, ratio, dwdh, orig_shape):
        pred = preds.squeeze(0).astype(np.float32, copy=False)

        if pred.ndim != 2:
            raise RuntimeError(f"Unexpected YOLO output shape={preds.shape}")

        # (84,8400) -> (8400,84)
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T

        boxes = pred[:, 0:4]
        scores_all = pred[:, 4:]
        cls = scores_all.argmax(axis=1)
        conf = scores_all.max(axis=1)

        m = conf >= self.conf_thres
        boxes = boxes[m]
        conf = conf[m]
        cls = cls[m]
        if boxes.size == 0:
            return []

        # xywh -> xyxy
        xywh = boxes
        xyxy = np.zeros_like(xywh)
        xyxy[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
        xyxy[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
        xyxy[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
        xyxy[:, 3] = xywh[:, 1] + xywh[:, 3] / 2

        dw, dh = dwdh
        xyxy[:, [0, 2]] -= dw
        xyxy[:, [1, 3]] -= dh
        xyxy /= ratio[0]

        h0, w0 = orig_shape
        xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, w0 - 1)
        xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, h0 - 1)

        keep = nms_boxes(xyxy, conf, iou_thres=self.iou_thres)
        return [(xyxy[i], float(conf[i]), int(cls[i])) for i in keep]

    def infer(self, bgr: np.ndarray):
        inp, ratio, dwdh = self.preprocess(bgr)
        outs = self.runner.infer(inp)
        if len(outs) != 1:
            shapes = [o.shape for o in outs]
            raise RuntimeError(f"YOLO engine has {len(outs)} outputs {shapes}; please export single-output engine.")
        return self.postprocess(outs[0], ratio, dwdh, bgr.shape[:2])

    def close(self):
        self.runner.close()


# ---------------------
# ROI 畫圖 + 警告
# ---------------------
def pick_left_right_lanes(coords, img_w):
    center = img_w / 2.0
    candidates = []
    for lane in coords:
        if len(lane) < 6:
            continue
        pts = np.array(lane, dtype=np.int32)
        bx = pts[np.argmax(pts[:, 1]), 0]
        candidates.append((bx, pts))

    left_cands = [c for c in candidates if c[0] < center]
    right_cands = [c for c in candidates if c[0] > center]
    left = max(left_cands, key=lambda x: x[0])[1] if left_cands else None
    right = min(right_cands, key=lambda x: x[0])[1] if right_cands else None
    return left, right


def draw_lane_area_on_roi(roi, coords):
    global current_lane_boundaries
    img = roi.copy()

    for lane in coords:
        for (x, y) in lane:
            cv2.circle(img, (int(x), int(y)), 2, (0, 255, 0), -1)

    left, right = pick_left_right_lanes(coords, img.shape[1])
    if left is None or right is None:
        current_lane_boundaries = None
        return img

    left = left[np.argsort(left[:, 1])[::-1]]
    right = right[np.argsort(right[:, 1])[::-1]]

    pts = np.vstack((left, np.flipud(right)))
    if pts.shape[0] >= 3:
        overlay = img.copy()
        poly = pts.reshape((-1, 1, 2)).astype(np.int32)
        cv2.fillPoly(overlay, [poly], color=(255, 191, 0))
        img = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)

        image_center = img.shape[1] // 2
        n = min(len(left), len(right))
        lane_width_est = np.mean(np.abs(left[:n, 0] - right[:n, 0])) / 2.0
        current_lane_boundaries = (image_center - lane_width_est, image_center + lane_width_est)

    return img


COCO_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def draw_dets_on_roi_and_update_warning(roi, dets, watch_classes=(0, 2)):
    global warning_active, current_lane_boundaries

    img = roi
    h = img.shape[0]
    yellow_th = int(0.30 * h)
    red_th = int(0.45 * h)

    for (xyxy, conf, cls) in dets:
        x1, y1, x2, y2 = xyxy.astype(int)
        label = COCO_NAMES.get(cls, str(cls))

        color = (0, 255, 0)
        if cls in watch_classes:
            obj_h = y2 - y1
            if obj_h >= red_th:
                color = (0, 0, 255)
                if current_lane_boundaries is not None:
                    cx = (x1 + x2) / 2.0
                    left, right = current_lane_boundaries
                    if left <= cx <= right:
                        warning_active = True
            elif obj_h >= yellow_th:
                color = (0, 255, 255)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{label} {conf:.2f}", (x1, max(0, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


# ---------------------
# ROI -> Full frame 映射（解決畫面扁）
# ---------------------
def map_roi_point_to_orig(x_roi, y_roi, orig_w, orig_h):
    sx = orig_w / float(ROI_RESIZE_W)
    sy = orig_h / float(ROI_RESIZE_H)
    x = int(x_roi * sx)
    y = int((y_roi + ROI_CROP_Y0) * sy)
    return x, y


def render_overlays_on_full_frame(frame_orig, coords, dets):
    h0, w0 = frame_orig.shape[:2]
    out = frame_orig.copy()

    # lane polygon
    left, right = pick_left_right_lanes(coords, ROI_W)
    if left is not None and right is not None:
        left = left[np.argsort(left[:, 1])[::-1]]
        right = right[np.argsort(right[:, 1])[::-1]]
        pts_roi = np.vstack((left, np.flipud(right))).astype(np.int32)
        if pts_roi.shape[0] >= 3:
            pts_full = np.array([map_roi_point_to_orig(int(x), int(y), w0, h0) for x, y in pts_roi], dtype=np.int32)
            poly = pts_full.reshape((-1, 1, 2))
            overlay = out.copy()
            cv2.fillPoly(overlay, [poly], color=(255, 191, 0))
            out = cv2.addWeighted(out, 0.7, overlay, 0.3, 0)

    # lane points
    for lane in coords:
        for (x, y) in lane:
            X, Y = map_roi_point_to_orig(int(x), int(y), w0, h0)
            cv2.circle(out, (X, Y), 2, (0, 255, 0), -1)

    # det boxes
    for (xyxy, conf, cls) in dets:
        x1, y1, x2, y2 = xyxy.astype(int)
        X1, Y1 = map_roi_point_to_orig(x1, y1, w0, h0)
        X2, Y2 = map_roi_point_to_orig(x2, y2, w0, h0)
        label = COCO_NAMES.get(cls, str(cls))
        cv2.rectangle(out, (X1, Y1), (X2, Y2), (0, 255, 0), 2)
        cv2.putText(out, f"{label} {conf:.2f}", (X1, max(0, Y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return out


def cleanup():
    try:
        GPIO.output(buzzer_pin, GPIO.LOW)
    except Exception:
        pass
    try:
        GPIO.cleanup()
    except Exception:
        pass


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--lane_config", default="configs/culane_res34.py", type=str)
    p.add_argument("--lane_engine", default="weights/culane_res34.engine", type=str)

    p.add_argument("--yolo_engine", default="yolov8n.engine", type=str)
    p.add_argument("--yolo_imgsz", default=640, type=int)
    p.add_argument("--yolo_conf", default=0.25, type=float)
    p.add_argument("--yolo_iou", default=0.45, type=float)

    p.add_argument("--display", default="roi", choices=["roi", "full"])
    p.add_argument("--yolo_every", default=2, type=int)

    p.add_argument("--camera", default=0, type=int)
    p.add_argument("--cam_w", default=1280, type=int)
    p.add_argument("--cam_h", default=720, type=int)
    p.add_argument("--cam_fps", default=30, type=int)
    return p.parse_args()


def main():
    global warning_active, buzzer_start_time, buzzer_state

    args = get_args()

    lane = UFLDv2LaneTRT(args.lane_engine, args.lane_config, print_bindings=True)
    yolo = YOLOv8TRT(args.yolo_engine, imgsz=args.yolo_imgsz, conf_thres=args.yolo_conf, iou_thres=args.yolo_iou, print_bindings=True)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.cam_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.cam_h)
    cap.set(cv2.CAP_PROP_FPS, args.cam_fps)
    if not cap.isOpened():
        raise RuntimeError("Failed to open camera via V4L2")

    cv2.namedWindow("UFLDv2 + YOLOv8", cv2.WINDOW_NORMAL)
    prev = cv2.getTickCount()

    last_dets = []
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            roi = cv2.resize(frame, (ROI_RESIZE_W, ROI_RESIZE_H), interpolation=cv2.INTER_AREA)
            roi = roi[ROI_CROP_Y0:ROI_CROP_Y1, :, :]  # 1600x320

            cur = cv2.getTickCount()
            fps = cv2.getTickFrequency() / max(cur - prev, 1)
            prev = cur

            # Lane every frame
            roi0, coords = lane.infer(roi)
            out_roi = draw_lane_area_on_roi(roi0, coords)

            # YOLO every N frames
            if args.yolo_every <= 1 or (frame_idx % args.yolo_every == 0):
                last_dets = yolo.infer(out_roi)
            dets = last_dets
            out_roi = draw_dets_on_roi_and_update_warning(out_roi, dets, watch_classes=(0, 2))

            # 蜂鳴器
            if warning_active:
                beep_buzzer_non_blocking()
            else:
                GPIO.output(buzzer_pin, GPIO.LOW)
                buzzer_start_time = None
                buzzer_state = False
            warning_active = False

            # 顯示
            if args.display == "full":
                out = render_overlays_on_full_frame(frame, coords, dets)
            else:
                out = out_roi

            cv2.putText(out, f"FPS: {fps:.2f}", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(out, f"YOLO every {args.yolo_every} frame(s)", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("UFLDv2 + YOLOv8", out)

            frame_idx += 1
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        try:
            cap.release()
        except Exception:
            pass
        try:
            yolo.close()
        except Exception:
            pass
        try:
            lane.close()
        except Exception:
            pass
        cleanup()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
