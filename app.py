# app.py
# This script creates a user-friendly web interface using Streamlit
# to interact with the person tracking model.

import streamlit as st
from tracking import process_video_with_tracking
import os
import tempfile
from ultralytics import YOLO

# --- Page Configuration ---
st.set_page_config(
    page_title="Person Tracker App",
    page_icon="🚶",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Initialize Session State ---
# This is crucial for keeping track of the video path across reruns.
if 'output_video_path' not in st.session_state:
    st.session_state.output_video_path = None
if 'person_count' not in st.session_state:
    st.session_state.person_count = None
if 'uploaded_file_name' not in st.session_state:
    st.session_state.uploaded_file_name = None


# --- Sidebar ---
st.sidebar.title("⚙️ Configuration")
st.sidebar.markdown(
    "This demo uses a pre-trained YOLOv8n model. "
    "For a custom model, you would first need to run `train.py`."
)

# --- Use a pre-trained model directly ---
model_path = 'yolov8n.pt'
st.sidebar.success(f"Using pre-trained model: `{model_path}`")
try:
    YOLO(model_path)
except Exception as e:
    st.sidebar.error(f"Could not load pre-trained model. Error: {e}")
    model_path = None


# --- Main Application ---
st.title("🚶‍♂️ Person Tracking with YOLOv8")
st.markdown(
    "Upload a video file to detect and track people. The processed video will show "
    "bounding boxes and unique IDs for each person."
)

uploaded_file = st.file_uploader(
    "Choose a video file",
    type=["mp4", "avi", "mov", "mkv"]
)

if uploaded_file is not None:
    # FIX: Reset state if a new file is uploaded
    if st.session_state.uploaded_file_name != uploaded_file.name:
        st.session_state.output_video_path = None
        st.session_state.person_count = None
        st.session_state.uploaded_file_name = uploaded_file.name

    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        temp_video_path = tmp_file.name

    st.subheader("Original Video")
    st.video(temp_video_path)

    if st.button("Start Tracking", use_container_width=True):
        if model_path:
            with st.spinner("Processing video... This may take a while depending on video length."):
                try:
                    # Process the video and get the results
                    output_path, count = process_video_with_tracking(
                        video_path=temp_video_path,
                        model_path=model_path
                    )
                    # FIX: Save results to session state
                    st.session_state.output_video_path = output_path
                    st.session_state.person_count = count

                except Exception as e:
                    st.error(f"An error occurred during processing: {e}")
                    st.session_state.output_video_path = None # Clear on error
        else:
            st.error("Cannot process. The pre-trained model could not be loaded.")

    # FIX: Display results if they exist in the session state
    if st.session_state.output_video_path:
        st.subheader("✅ Processed Video")
        st.success(f"**Found {st.session_state.person_count} unique people in the video.**")

        with open(st.session_state.output_video_path, 'rb') as video_file:
            video_bytes = video_file.read()
        st.video(video_bytes)

        # Use the stored bytes for the download button
        st.download_button(
            label="📥 Download Processed Video",
            data=video_bytes,
            file_name=os.path.basename(st.session_state.output_video_path),
            mime="video/mp4",
            use_container_width=True
        )

else:
    st.info("Please upload a video file to begin.")

