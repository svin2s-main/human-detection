<p align="center">
  <a href="./README.md">🇬🇧 English</a> •
  <a href="./README.ru.md">🇷🇺 Русский</a>
</p>

<h1 align="center">🚶‍♂️ Real-Time Human Detection & Zone Counting System</h1>

<p align="center">
<b>High-performance pedestrian detection, tracking and ROI-based counting powered by TensorRT.</b>
</p>

<p align="center">
Designed for real-time analytics using surveillance cameras, top-down views, and drone footage.
</p>

<p align="center">

<img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white">
<img src="https://img.shields.io/badge/YOLOv8-Ultralytics-111F68?logo=yolo&logoColor=white">
<img src="https://img.shields.io/badge/TensorRT-NVIDIA-76B900?logo=nvidia&logoColor=white">
<img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white">
<img src="https://img.shields.io/badge/ByteTrack-MOT-blue">
<img src="https://img.shields.io/badge/ONNX-005CED?logo=onnx&logoColor=white">
<img src="https://img.shields.io/badge/License-MIT-green">

</p>

<p align="center">
<a href="#-features">Features</a> •
<a href="#-architecture">Architecture</a> •
<a href="#-tech-stack">Tech Stack</a> •
<a href="#-quick-start">Quick Start</a> •
<a href="#-screenshots">Screenshots</a>
</p>

---

# 📖 Overview

A high-performance computer vision system for **real-time pedestrian detection, multi-object tracking, and ROI-based counting**.

The project is optimized for **resource-constrained hardware** and **challenging camera perspectives**, including:

- 🚁 Drone footage
- 📹 Top-down surveillance cameras
- 🚦 Crosswalk monitoring
- 🏢 Smart city analytics
- 🚶 Crowd monitoring

The pipeline combines **YOLOv8**, **TensorRT**, **ByteTrack**, and a custom **Smart Spatial-Temporal Re-ID** algorithm to achieve high accuracy while maintaining excellent FPS.

---

# 🏗 Architecture

```
Camera / Video
      │
      ▼
YOLOv8 TensorRT Engine
      │
      ▼
 ByteTrack Tracker
      │
      ▼
 Smart Re-ID
      │
      ▼
 ROI Filtering
      │
      ▼
 Live Counter
```

---

# 🎥 Demo

[Watch Demo](https://youtu.be/97MAByteFPs)

---

# ✨ Features

## 🚀 Detection

- 🎯 YOLOv8 fine-tuned on the **VisDrone** dataset
- 🚁 Optimized for aerial and top-down perspectives
- 👥 Accurate detection of small pedestrians
- ⚡ NVIDIA TensorRT optimized inference

---

## 📍 Tracking

- ByteTrack multi-object tracking
- Stable object IDs
- Occlusion recovery
- Fast association between frames

---

## 🧠 Smart Spatial-Temporal Re-ID

One of the key features of this project.

If a pedestrian disappears because of:

- another person,
- camera shake,
- temporary occlusion,

the system restores the **original tracking ID** once the person reappears.

Unlike a standard tracker, this prevents duplicate counting.

---

## 📐 Interactive ROI

- Draw any polygon directly with the mouse.
- Unlimited polygon vertices.
- Easy ROI editing.
- No hardcoded coordinates.

---

## 🎯 Precise Counting

Instead of checking the Bounding Box center,

the system uses the **bottom-center point** (feet contact point).

This significantly improves accuracy for:

- top-view cameras
- drone footage
- surveillance cameras

---

## ⚡ Performance Optimizations

- TensorRT Engine
- ONNX Runtime
- Optimized NMS
- GPU inference
- Low latency
- High FPS

---

# 🧱 Tech Stack

| Category | Technology |
|------------|------------|
| 🐍 Language | Python 3.10+ |
| 👁 Computer Vision | OpenCV |
| 🎯 Detector | Ultralytics YOLOv8 |
| 🚀 Inference | TensorRT |
| 🔄 Model Format | ONNX |
| 👣 Tracking | ByteTrack |
| 📐 Geometry | NumPy |
| 📍 ROI | Ray Casting Point-in-Polygon |

---

# 📁 Project Structure

```text
human-pr/
│
├── custom_bytetrack.yaml
├── person_counter.py
├── visdrone_person.engine
├── test.mp4
└── README.md
```

---

# 🚀 Quick Start

## 1. Clone Repository

```bash
git clone https://github.com/svin2s-main/human-detection.git

cd human-pr
```

---

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 3. Download TensorRT Engine

Place

```
visdrone_person.engine
```

inside the project folder.

---

## 4. Run

```bash
python person_counter.py
```

---

# 🎯 Use Cases

- 🚶 Pedestrian Counting
- 🚦 Crosswalk Analytics
- 🏢 Smart Buildings
- 🛍 Retail Analytics
- 🚁 Drone Surveillance
- 🎥 CCTV Monitoring
- 🌆 Smart City Solutions

---

# ⭐ Highlights

- ⚡ TensorRT acceleration
- 🎯 YOLOv8 VisDrone fine-tuned
- 🚀 High FPS
- 👣 ByteTrack tracking
- 🧠 Smart Spatial-Temporal Re-ID
- 📍 Polygon ROI
- 🎯 Bottom-point zone detection
- 🚁 Optimized for top-down cameras
- 📊 Accurate people counting
