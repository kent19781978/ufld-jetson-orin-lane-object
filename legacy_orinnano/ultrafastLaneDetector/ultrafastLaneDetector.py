import cv2
import torch
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import scipy.special
import numpy as np
import torchvision.transforms as transforms
from PIL import Image
from enum import Enum
from .model import parsingNet


# 設置車道線顏色
lane_colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]
# 設置不同數據集的錨點
tusimple_row_anchor = [64, 68, 72, 76, 80, 84, 88, 92, 96, 100, 104, 108, 112,
                       116, 120, 124, 128, 132, 136, 140, 144, 148, 152, 156, 160, 164,
                       168, 172, 176, 180, 184, 188, 192, 196, 200, 204, 208, 212, 216,
                       220, 224, 228, 232, 236, 240, 244, 248, 252, 256, 260, 264, 268,
                       272, 276, 280, 284]
culane_row_anchor = [121, 131, 141, 150, 160, 170, 180, 189, 199, 209, 219, 228, 238, 248, 258, 267, 277, 287]

# 設置模型類型
class ModelType(Enum):
    TUSIMPLE = 0
    CULANE = 1


# 模型配置類
class ModelConfig:
    def __init__(self, model_type):
        if model_type == ModelType.TUSIMPLE:
            self.init_tusimple_config()
        else:
            self.init_culane_config()

    def init_tusimple_config(self):
        self.img_w = 1280
        self.img_h = 720
        self.row_anchor = tusimple_row_anchor
        self.griding_num = 100
        self.cls_num_per_lane = 56

    def init_culane_config(self):
        self.img_w = 1640
        self.img_h = 590
        self.row_anchor = culane_row_anchor
        self.griding_num = 200
        self.cls_num_per_lane = 18


# TensorRT 車道檢測類
class TensorRTLaneDetector:
    def __init__(self, engine_path):
        # 讀取 TensorRT 引擎
        self.TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.runtime = trt.Runtime(self.TRT_LOGGER)
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        
        # 檢查是否成功創建引擎和上下文
        if not self.engine:
            raise RuntimeError("Failed to create TensorRT engine.")
        self.context = self.engine.create_execution_context()
        if not self.context:
            raise RuntimeError("Failed to create TensorRT context.")

        # 分配 CUDA 緩衝區
        self.inputs, self.outputs, self.bindings, self.stream = [], [], [], cuda.Stream()

        for binding in self.engine:
            # 計算緩衝區大小
            size = trt.volume(self.engine.get_binding_shape(binding)) * self.engine.max_batch_size
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))

            # 檢查 dtype 是否為 np.bool_ 並替換
            if dtype == np.bool_:
                dtype = bool

            # 分配對應的 CUDA 緩衝區
            if self.engine.binding_is_input(binding):
                input_buffer = cuda.mem_alloc(size * np.dtype(dtype).itemsize)
                self.inputs.append(input_buffer)
            else:
                output_buffer = cuda.mem_alloc(size * np.dtype(dtype).itemsize)
                self.outputs.append(output_buffer)
            self.bindings.append(int(input_buffer if self.engine.binding_is_input(binding) else output_buffer))

    def detect_lanes(self, frame):
    # 預處理 frame 為模型需要的格式
        input_data = self.preprocess_frame(frame)
        cuda.memcpy_htod_async(self.inputs[0], input_data, self.stream)

    # 推理
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)

    # 檢查輸出的 binding 名稱
        output_binding_index = self.engine.get_binding_index(self.engine.get_binding_name(1))  # 這裡假設 output 是第二個 binding
        output_shape = self.engine.get_binding_shape(output_binding_index)
    
        output_data = np.empty(output_shape, dtype=np.float32)

    # 將結果從 GPU 傳回主機內存
        cuda.memcpy_dtoh_async(output_data, self.outputs[0], self.stream)
        self.stream.synchronize()

        return self.postprocess_lanes(output_data)


    @staticmethod
    def preprocess_frame(frame):
        # 將 frame 處理為適合模型的格式
        frame_resized = cv2.resize(frame, (800, 288))
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        frame_rgb = frame_rgb.astype(np.float32) / 255.0
        frame_normalized = (frame_rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        frame_transposed = np.transpose(frame_normalized, (2, 0, 1))
        
        # 使用 ascontiguousarray 確保數組內存連續
        return np.ascontiguousarray(np.expand_dims(frame_transposed, axis=0).astype(np.float32))

    @staticmethod
    def postprocess_lanes(output_data):
        # 處理 TensorRT 的輸出，這裡可以添加你的後處理邏輯
        lanes_points = output_data[0]  # 根據需要解析 output_data
        return lanes_points


# PyTorch 模型檢測類（如果需要用 PyTorch 進行推理，也可以保留這部分）
class UltrafastLaneDetector():
    def __init__(self, model_path, model_type=ModelType.TUSIMPLE, use_gpu=True):
        self.use_gpu = use_gpu and torch.cuda.is_available()

        # 根據模型類型加載配置
        self.cfg = ModelConfig(model_type)

        # 初始化模型
        self.model = self.initialize_model(model_path, self.cfg, self.use_gpu)

        # 初始化影像轉換
        self.img_transform = self.initialize_image_transform()

    @staticmethod
    def initialize_model(model_path, cfg, use_gpu):
        net = parsingNet(pretrained=False, backbone='18', cls_dim=(cfg.griding_num + 1, cfg.cls_num_per_lane, 4), use_aux=False)

        state_dict = torch.load(model_path, map_location='cuda' if use_gpu else 'cpu')['model']
        compatible_state_dict = {k[7:] if 'module.' in k else k: v for k, v in state_dict.items()}
        net.load_state_dict(compatible_state_dict, strict=False)

        if use_gpu:
            net = net.cuda()
            print(f"Model is on device: {next(net.parameters()).device}")
        
        net.eval()
        return net

    @staticmethod
    def initialize_image_transform():
        return transforms.Compose([
            transforms.Resize((288, 800)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def detect_lanes(self, image, draw_points=True):
        input_tensor = self.prepare_input(image)
        output = self.inference(input_tensor)
        self.lanes_points, self.lanes_detected = self.process_output(output, self.cfg)
        visualization_img = self.draw_lanes(image, self.lanes_points, self.lanes_detected, self.cfg, draw_points)
        return visualization_img

    def prepare_input(self, img):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img)
        input_img = self.img_transform(img_pil)
        input_tensor = input_img[None, ...]

        if self.use_gpu:
            input_tensor = input_tensor.cuda()

        return input_tensor

    def inference(self, input_tensor):
        with torch.no_grad():
            output = self.model(input_tensor)
        return output

    @staticmethod
    def process_output(output, cfg):
        processed_output = output[0].data.cpu().numpy()
        processed_output = processed_output[:, ::-1, :]
        prob = scipy.special.softmax(processed_output[:-1, :, :], axis=0)
        idx = np.arange(cfg.griding_num) + 1
        idx = idx.reshape(-1, 1, 1)
        loc = np.sum(prob * idx, axis=0)
        processed_output = np.argmax(processed_output, axis=0)
        loc[processed_output == cfg.griding_num] = 0
        processed_output = loc

        col_sample = np.linspace(0, 800 - 1, cfg.griding_num)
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
                        lane_point = [
                            int(processed_output[point_num, lane_num] * col_sample_w * cfg.img_w / 800) - 1,
                            int(cfg.img_h * (cfg.row_anchor[cfg.cls_num_per_lane - 1 - point_num] / 288)) - 1
                        ]
                        if lane_point[0] >= 0 and lane_point[1] >= 0:
                            lane_points.append(lane_point)
            else:
                lanes_detected.append(False)
            lanes_points.append(lane_points)

        max_length = max(len(points) for points in lanes_points)
        padded_lanes_points = [points + [(-1, -1)] * (max_length - len(points)) for points in lanes_points]
        return np.array(padded_lanes_points, dtype=np.int32), np.array(lanes_detected)

    @staticmethod
    def draw_lanes(input_img, lanes_points, lanes_detected, cfg, draw_points=True):
        visualization_img = cv2.resize(input_img, (cfg.img_w, cfg.img_h), interpolation=cv2.INTER_AREA)

        if draw_points:
            for lane_num, lane_points in enumerate(lanes_points):
                color = lane_colors[lane_num]
                for lane_point in lane_points:
                    if lane_point[0] != -1 and lane_point[1] != -1:
                        cv2.circle(visualization_img, tuple(lane_point), 3, color, -1)

        return visualization_img
