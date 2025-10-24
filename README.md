# RTMDet Real-Time Object Detection

A C++ implementation of RTMDet object detection using ONNX Runtime and OpenCV for real-time video processing.

## Features

- Real-time object detection on video files
- ONNX Runtime inference engine
- Letterbox preprocessing with proper scaling
- Person detection filtering (configurable)
- Clean UI with navy blue bounding boxes and corner markers

## Requirements

- OpenCV 4.x
- ONNX Runtime
- C++17 compatible compiler
- RTMDet model file: `rtmdet_s.onnx` or any other version exported to onnx

## Model
Compatible with RTMDet ONNX models. Download from [MMDetection model zoo](https://github.com/open-mmlab/mmdetection).

## COCO Classes

Supports all 80 COCO object classes including person, car, bicycle, dog, cat, etc.

## Exemple result
<img width="901" height="499" alt="Screenshot from 2025-10-24 15-41-16" src="https://github.com/user-attachments/assets/85b39103-814c-4ccf-8226-d7b06f14395b" />
<img width="901" height="499" alt="Screenshot from 2025-10-24 15-40-26" src="https://github.com/user-attachments/assets/27e40523-547b-4cb5-9495-4bad50601340" />

## To go further
  -Thread pools can easly be implemented to optimize the real-time processing of images.
  
  -I'm working in my free time on detection on a custom model of dangerous object on cctv such as weapons for critical area security (airports ,train stations, banks,...).
  
  -The code can be cleaned and seperated into different classes (preprocessing step,..) with header files (lack of time i haven't done it here).
  
