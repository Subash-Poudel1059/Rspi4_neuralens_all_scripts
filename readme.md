# Raspberry Pi 4 NeuraLens (All-in-One Scripts)

![alt text](https://img.shields.io/badge/license-MIT-blue.svg)
![alt text](https://img.shields.io/badge/python-3.9-green.svg)
![alt text](https://img.shields.io/badge/hardware-Raspberry%20Pi%204B-red.svg)
![alt text](https://img.shields.io/badge/status-deployment-blue.svg)

This repository contains the complete suite of execution scripts for **NeuraLens**. It integrates object detection, face recognition, and cloud-based reasoning into a unified system ready for deployment on the Raspberry Pi 4B.

## 🚀 Overview
The "All Scripts" repository is the production-ready engine of NeuraLens. It manages the multi-threaded execution of the **Offline Safety Loop** (NCNN-based YOLOv8) and the **Online Cognitive Layer** (Google Gemini API), while handling all hardware interrupts from the Smart Cane and the wearable headset.

## ✨ Key Features
* **Integrated Main Loop:** Coordinated execution of `main.py` which manages all sub-modules (Vision, Speech, Hardware).
* **Face Enrollment Suite:** Scripts to capture, preprocess, and store 512-dimensional embeddings in `face_db.pkl`.
* **NCNN Inference Pipeline:** Highly optimized scripts for running YOLOv8n Generalized (80 class) and Specialized (20 class) models.
* **Audio Arbitration:** Logic to duck background audio when Priority 1 "Proximity Beeps" or Priority 2 "Identity Greetings" occur.
* **System Utilities:** Includes auto-start scripts, thermal monitoring, and battery level logging.

## 🛠 Tech Stack
* **Language:** Python 3.9
* **Inference Engines:** NCNN, ONNX Runtime
* **Cloud API:** Google Gemini 1.5 Flash
* **Voice Engines:** Vosk, eSpeak, pyttsx3, gTTS
* **Hardware Libraries:** RPi.GPIO, Smbus, Picamera/OpenCV

## 📦 Installation

**1. Clone the repository:**
```bash
git clone https://github.com/Subash-Poudel1059/Rspi4_neuralens_all_scripts
cd Rspi4_neuralens_all_scripts