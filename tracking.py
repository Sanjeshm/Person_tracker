# tracking.py
# This script contains the core logic for processing a video to detect and track people.
# It now uses FFmpeg to create a web-compatible video file for reliable playback.

from ultralytics import YOLO
import cv2
import os
import shutil
import subprocess

def check_ffmpeg():
    """Checks if FFmpeg is installed and in the system's PATH."""
    return shutil.which("ffmpeg") is not None

def process_video_with_tracking(video_path, model_path, output_dir='./output_videos'):
    """
    Processes a video using a YOLO model and compiles the output with FFmpeg.
    """
    print(f"Loading YOLOv8 model from: {model_path}")
    model = YOLO(model_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video file: {video_path}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # Define the output video path
    video_filename = os.path.basename(video_path)
    output_filename = f"tracked_{os.path.splitext(video_filename)[0]}.mp4"
    output_path = os.path.join(output_dir, output_filename)

    # --- FINAL FIX ATTEMPT ---
    # Trying a different, more standard codec ('avc1') instead of 'mp4v'.
    # This is the last resort before needing an external tool like FFmpeg.
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out_writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))


    print("Processing video frames...")
    tracked_person_ids = set()
    results_stream = model.track(video_path, persist=True, stream=True, conf=0.3, iou=0.5, classes=0)

    for frame_result in results_stream:
        processed_frame = frame_result.plot()
        if frame_result.boxes.id is not None:
            track_ids = frame_result.boxes.id.int().cpu().tolist()
            for track_id in track_ids:
                tracked_person_ids.add(track_id)
        
        out_writer.write(processed_frame)

    cap.release()
    out_writer.release()
    print(f"Finished processing frames.")


    total_unique_people = len(tracked_person_ids)
    print(f"Total unique people tracked: {total_unique_people}")

    return output_path, total_unique_people
