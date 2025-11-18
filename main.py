import os
import cv2
from ultralytics import YOLO
from dotenv import load_dotenv

def main():
    """
    Main function to run the vehicle detection process.
    """
    # Load environment variables from .env file
    load_dotenv()

    # Get configuration from environment variables
    input_video_path = os.getenv("INPUT_VIDEO_PATH")
    model_name = os.getenv("MODEL_NAME")
    confidence_threshold = float(os.getenv("CONFIDENCE_THRESHOLD"))

    # --- 1. Validate Inputs ---
    if not os.path.exists(input_video_path):
        print(f"Error: Input video not found at '{input_video_path}'")
        return

    print("Configuration loaded:")
    print(f"  - Input Video: {input_video_path}")
    print(f"  - Model: {model_name}")
    print(f"  - Confidence: {confidence_threshold}")

    # --- 2. Load the pre-trained YOLOv8 model ---
    try:
        model = YOLO(model_name)
    except Exception as e:
        print(f"Error loading YOLO model: {e}")
        return

    # --- 3. Open the video file ---
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        print("Error: Could not open video file.")
        return

    # --- 4. Get video properties for the output ---
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # --- 5. Define the output video writer ---
    # Create the output directory if it doesn't exist
    os.makedirs("output", exist_ok=True)
    output_video_path = os.path.join("output", "step1_detection_output.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

    print("\nProcessing video... Press 'q' to stop.")

    # --- 6. Process each frame of the video ---
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # Run YOLOv8 inference on the frame
        results = model.predict(frame, conf=confidence_threshold)

        # The 'results' object contains detections.
        # The .plot() method is a handy utility to draw all detections on the frame.
        annotated_frame = results[0].plot()

        # Display the frame with detections
        cv2.imshow("YOLOv8 Vehicle Detection", annotated_frame)

        # Write the annotated frame to the output video
        out.write(annotated_frame)

        # Check for 'q' key press to exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # --- 7. Release resources ---
    print(f"\nProcessing finished. Output saved to '{output_video_path}'")
    cap.release()
    out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()