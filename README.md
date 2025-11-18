# Smart Traffic Flow Analyzer

This project is a computer vision application designed to analyze traffic flow from a video feed. It uses the YOLOv8 object detection model to identify and track vehicles, enabling functionalities like vehicle counting and speed estimation.

This repository covers Step 1: **Vehicle Detection**.

## Features (Step 1)
-   Detects vehicles (cars, trucks, buses) in a video.
-   Uses a pre-trained YOLOv8 model for high-accuracy detection.
-   Draws bounding boxes and labels on the detected objects.
-   Saves the processed video to an output file.
-   Configuration is managed via an `.env` file for easy setup.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/smart-traffic-analyzer.git
    cd smart-traffic-analyzer
    ```

2.  **Create a Python virtual environment:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows use `venv\Scripts\activate`
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Configuration

1.  **Create a `.env` file** by copying the example template:
    ```bash
    cp .env.example .env
    ```

2.  **Place your input video** inside the `videos/` directory.

3.  **Update the `.env` file** with the correct path to your video file if it's named differently than the default.
    ```ini
    INPUT_VIDEO_PATH="videos/your_video_name.mp4"
    ```

## Usage

Once the installation and configuration are complete, run the main script from the root directory of the project:

```bash
python main.py
```

The script will process the video specified in your `.env` file. A window will pop up showing the real-time detection. Press the **'q'** key to stop the process at any time.

The final output video, with all detections drawn, will be saved in the `output/` directory.