# Automated Object Detection System for Drone Imagery Using YOLOv8

A minimal viable prototype (MVP) for an automated object detection system designed specifically for aerial images captured by drones. This system utilizes a custom-trained YOLOv8 model to identify objects in drone footage.

## Overview

This project focuses on developing a practical and efficient object detection solution for drone imagery. It leverages the power of the YOLOv8 architecture, fine-tuned on a custom dataset annotated with Label Studio, to achieve high accuracy in detecting relevant objects from aerial perspectives. The implementation prioritizes real-world performance and avoids unnecessary complexity, making it a streamlined tool for drone-based applications.

The system addresses the unique challenges presented by drone-acquired data, including variations in altitude, camera angles, and lighting conditions.

## Key Features

*   **High-Accuracy Detection:** Employs a fine-tuned YOLOv8 model for robust object detection.
*   **Custom Dataset Training:** Trained on a specialized dataset reflecting real-world drone imagery scenarios.
*   **Efficient Implementation:** Built with Python, Ultralytics, and OpenCV for optimized performance.
*   **GPU-Accelerated Training:** Model training pipeline utilizes Google Colab and CUDA for speed.
*   **MVP Focus:** Prioritizes core functionality and practical usability over excessive modularity.
*   **Real-time Potential:** Designed with considerations for processing drone video feeds (though specific real-time implementation details may vary).

## Technologies Used

*   **Python 3.10+**
*   **YOLOv8 (Ultralytics)**
*   **OpenCV**
*   **PyTorch**
*   **Label Studio** (for dataset annotation)
*   **Google Colab** (for model training)
*   **PyQt6** 


## Tests

See the [Python 3.11 test setup](tests/README.md) to run the suite locally without a GPU or display.

## License

This project is available under dual licensing terms:
- **Non-Commercial License**: Free for non-commercial use, research, and educational purposes
- **Commercial License**: Required for any commercial use or applications

See [LICENSE.md](LICENSE.md) for detailed terms and conditions.

For commercial licensing inquiries, please contact:
Roman Hrabkov (roman.hrabkov@gmail.com)

