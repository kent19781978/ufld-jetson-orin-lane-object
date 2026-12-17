# UFLD / UFLDv2 Lane & Object Detection on NVIDIA Jetson Orin (TensorRT)

在 NVIDIA Jetson Orin 系列上，以 **TensorRT** 加速 **Ultra-Fast Lane Detection (UFLD / UFLDv2)** 車道線偵測，並結合 **YOLOv8n** 物件偵測與 **Jetson GPIO 蜂鳴器** 警示的車載邊緣運算專案。

This repository contains two generations of the project:

| 資料夾 / 檔案 | 平台 | 模型 | 說明 |
| --- | --- | --- | --- |
| 根目錄 `ufldv2_r34_trt_cam_with_yolov8_v2.py`、`..._v3.py` | **Jetson Orin NX** | UFLDv2 (ResNet-34, CULane) + YOLOv8n，皆為 TensorRT engine | 對應研討會論文 **TCSE 2026**（已接受）之即時攝影機推論程式 |
| [`legacy_orinnano/`](legacy_orinnano/) | **Jetson Orin Nano** | UFLD (CULane) TensorRT + YOLOv8n TensorRT | 大學專題版本與 CPU / ONNX-CUDA / TensorRT 效能比較、夜間場景測試 |

---

## Project Overview

### 1. Jetson Orin NX：UFLDv2 + YOLOv8n TensorRT pipeline（TCSE 2026）

- **車道線**：UFLDv2 ResNet-34（CULane 設定，`configs/culane_res34.py`）轉為 TensorRT engine，輸出車道點並繪製可行駛車道區域。
- **物件偵測**：YOLOv8n TensorRT engine（letterbox + NMS 自行實作），標示 person / car / truck 等 COCO 類別。
- **警示邏輯**：當 person 或 car 的框高度超過畫面比例門檻（紅框），且其中心落在左右車道線之間時，觸發 GPIO 蜂鳴器（非阻塞式嗶聲）。
- **影像來源**：USB / CSI 攝影機，透過 V4L2（`cv2.CAP_V4L2`）擷取，預設 1280×720 @ 30 FPS。
- **v2 vs v3**
  - `v2`：基礎版本，在 UFLDv2 ROI 畫面上疊加車道與偵測框。
  - `v3`：新增 `--display full`，把 ROI 上的車道點與偵測框映射回原始全畫面（解決 ROI 顯示「很扁」的問題）；新增 `--yolo_every N`，YOLO 每 N 幀推論一次（預設 2）以提升 FPS；畫面顯示即時 FPS。

### 2. Jetson Orin Nano：UFLD TensorRT legacy & benchmarks

`legacy_orinnano/` 收錄大學專題時期在 Orin Nano 上的版本：

- `orinnano_ufld_yolov8_trt.py`：最終完整版主程式（原始檔名 `webcam備份.py`），包含 UFLD TensorRT + YOLOv8n TensorRT、夜間低亮度時的 CLAHE 增強、車道偏離（lane departure）與前方碰撞（collision）警示、GPIO 蜂鳴器。
- `benchmark_trt_cuda.py` / `benchmark_onnx_cuda.py` / `benchmark_pure_cpu.py`：同一測試影片下，TensorRT (CUDA)、ONNX Runtime (CUDA) 與純 CPU (PyTorch) 的逐幀延遲與 FPS 比較。
- `benchmark_night.py` / `benchmark_night_acc.py`：夜間場景車道線座標穩定度與誤報（false alarm）/ 準確度懲罰分析。
- `ultrafastLaneDetector/`：`benchmark_pure_cpu.py` 需要的 UFLD PyTorch 模型定義（來自 ibaiGorordo 的推論範例）。

---

## Performance Metrics

為避免把「純模型推論」與「含攝影機擷取的端到端系統」混為一談，統一以下寫法：

| 指標 | 數值 |
| --- | --- |
| UFLD 純模型推論（ONNX → TensorRT FP16，Jetson Orin Nano） | 約 **17.5–18 ms / frame**（約 **56–62 FPS**） |
| 含攝影機擷取之 720p 端到端系統 | 約 **30 FPS**（實測 **33.1 FPS**，約 33 ms） |

> The per-frame latency chart below (TensorRT CUDA + CPU post-processing, test video `10.mp4`) reports an average of **17.53 ms**, consistent with the ~17.5–18 ms pure-inference figure.

---

## Demo & Benchmark Visuals

### Orin NX：UFLDv2 + YOLOv8 即時畫面

| 車道區域 + 多輛卡車偵測 | 前方卡車 |
| --- | --- |
| ![trucks](assets/orin_nx_ufldv2_yolov8_trucks.png) | ![truck ahead](assets/orin_nx_ufldv2_yolov8_truck_ahead.png) |

| 側邊來車警示（紅框） |
| --- |
| ![side car warning](assets/orin_nx_ufldv2_yolov8_side_car_warning.png) |

*截圖已裁切，只保留推論視窗內容。*

### Orin Nano：Benchmark 圖表

| TensorRT 逐幀延遲（平均 17.53 ms） | TensorRT 平滑延遲 / FPS |
| --- | --- |
| ![latency](legacy_orinnano/assets/latency_chart_trt_cuda_10.png) | ![smoothed](legacy_orinnano/assets/smoothed_performance_chart_trt_cuda_10_win30.png) |

| 夜間場景左右車道 X 座標變化 |
| --- |
| ![night](legacy_orinnano/assets/night_lane_coordinates_plot_EN.png) |

---

## Repository Structure

```
.
├── ufldv2_r34_trt_cam_with_yolov8_v2.py   # Orin NX：UFLDv2 + YOLOv8n TRT（基礎版）
├── ufldv2_r34_trt_cam_with_yolov8_v3.py   # Orin NX：新增 --display full / --yolo_every
├── configs/culane_res34.py                # UFLDv2 CULane ResNet-34 設定
├── utils/config.py                        # UFLDv2 Config loader（來自官方 repo）
├── assets/                                # Orin NX 展示截圖
├── legacy_orinnano/                       # Orin Nano 專題版本與 benchmark
│   ├── orinnano_ufld_yolov8_trt.py
│   ├── benchmark_*.py
│   ├── ultrafastLaneDetector/
│   ├── assets/
│   └── LICENSE                            # MIT (c) 2021 Ibai Gorordo
├── LICENSE                                # MIT (c) 2022 zequn qin（UFLDv2）
└── README.md
```

模型權重（`.pth`）、ONNX、TensorRT engine 與測試影片**未包含**在本 repo，請依下方說明自行準備或轉換。

---

## Usage

### 環境（Jetson）

- NVIDIA JetPack（含 CUDA、TensorRT、OpenCV）
- Python 套件：`numpy`、`opencv-python`、`torch`、`tensorrt`、`pycuda`、`addict`（Jetson.GPIO 由 JetPack 提供）
- Legacy benchmark 另需：`scipy`、`pandas`、`matplotlib`、`onnxruntime-gpu`（ONNX 版本）、`torchvision`（CPU 版本）

### 準備 TensorRT engine

```bash
# UFLDv2：先用官方 repo 的 deploy/pt2onnx.py 匯出 ONNX，再轉 TensorRT FP16
/usr/src/tensorrt/bin/trtexec --onnx=culane_res34.onnx --saveEngine=weights/culane_res34.engine --fp16

# YOLOv8n：以 Ultralytics 匯出，或由 ONNX 轉 FP16 engine
yolo export model=yolov8n.pt format=engine imgsz=640 device=0 half=True
/usr/src/tensorrt/bin/trtexec --onnx=yolov8n.onnx --saveEngine=yolov8n_fp16.engine --fp16
```

建議目錄配置：

```
.
├── weights/culane_res34.engine
├── weights/yolov8n.engine      # v2 預設
└── yolov8n.engine              # v3 預設
```

### 執行 v2

```bash
python3 ufldv2_r34_trt_cam_with_yolov8_v2.py \
  --lane_config configs/culane_res34.py \
  --lane_engine weights/culane_res34.engine \
  --yolo_engine weights/yolov8n.engine
```

### 執行 v3

```bash
python3 ufldv2_r34_trt_cam_with_yolov8_v3.py \
  --lane_config configs/culane_res34.py \
  --lane_engine weights/culane_res34.engine \
  --yolo_engine yolov8n_fp16.engine \
  --display full \
  --yolo_every 2
```

### argparse 參數

| 參數 | v2 預設 | v3 預設 | 說明 |
| --- | --- | --- | --- |
| `--lane_config` | `configs/culane_res34.py` | 同左 | UFLDv2 設定檔 |
| `--lane_engine` | `weights/culane_res34.engine` | 同左 | UFLDv2 TensorRT engine |
| `--yolo_engine` | `weights/yolov8n.engine` | `yolov8n.engine` | YOLOv8 TensorRT engine |
| `--yolo_imgsz` | 640 | 640 | YOLO 輸入尺寸 |
| `--yolo_conf` | 0.25 | 0.25 | 信心門檻 |
| `--yolo_iou` | 0.45 | 0.45 | NMS IoU 門檻 |
| `--display` | – | `roi`（可選 `roi` / `full`） | `full` 將結果映射回原始畫面 |
| `--yolo_every` | – | 2 | YOLO 每 N 幀推論一次 |
| `--camera` | 0 | 0 | 攝影機 index |
| `--cam_w` / `--cam_h` | 1280 / 720 | 1280 / 720 | 擷取解析度 |
| `--cam_fps` | 30 | 30 | 攝影機 FPS |

按 `q` 離開視窗。

### 效能建議（來自 v3 程式註解）

```bash
sudo nvpmodel -m 0
sudo jetson_clocks
```

### Legacy（Orin Nano）

```bash
cd legacy_orinnano
# 將 ultrafast_lane_detector.trt、yolov8n_fp16.engine 放在此資料夾，測試影片放在 VIDEO/10.mp4
python3 orinnano_ufld_yolov8_trt.py
python3 benchmark_trt_cuda.py
python3 benchmark_onnx_cuda.py
python3 benchmark_pure_cpu.py     # 需要 models/culane_18.pth
python3 benchmark_night.py        # 使用 VIDEO/14.mp4
python3 benchmark_night_acc.py
```

Legacy 程式的模型與影片路徑寫在各檔案的 `main()` 內，請依實際位置修改。

---

## Hardware / GPIO Notes

- 蜂鳴器接在 **Jetson 40-pin header 的 BOARD 腳位 7**（`GPIO.setmode(GPIO.BOARD)`），程式以非阻塞方式切換輸出產生警示音。
- 使用 GPIO 需要適當權限（例如以具 GPIO 權限的使用者執行），並確認蜂鳴器電路與腳位電壓相容。
- 程式結束時會將蜂鳴器拉低並呼叫 `GPIO.cleanup()`。

---

## Third-Party Attribution

- **Ultra-Fast-Lane-Detection-v2** — [cfzd/Ultra-Fast-Lane-Detection-v2](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2), MIT License, Copyright (c) 2022 zequn qin。本 repo 的 `utils/config.py` 與 `configs/culane_res34.py` 來自該專案，全文見 [`LICENSE`](LICENSE)。
- **Ultrafast-Lane-Detection inference** — [ibaiGorordo/Ultrafast-Lane-Detection-Inference-Pytorch-](https://github.com/ibaiGorordo/Ultrafast-Lane-Detection-Inference-Pytorch-) 與 TensorRT 版本, MIT License, Copyright (c) 2021 Ibai Gorordo。`legacy_orinnano/` 的模型定義與部分推論流程以此為基礎，全文見 [`legacy_orinnano/LICENSE`](legacy_orinnano/LICENSE)。
- **Ultra-Fast-Lane-Detection** — [cfzd/Ultra-Fast-Lane-Detection](https://github.com/cfzd/Ultra-Fast-Lane-Detection)（UFLD 原始模型）。
- **YOLOv8** — [Ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0）。本 repo 未包含其程式碼或權重。
- **NVIDIA TensorRT / JetPack / Jetson.GPIO**。

本專案的整合程式、TensorRT 部署、警示邏輯與 benchmark 由 Anson Wang（王育荏）與專題團隊完成。
