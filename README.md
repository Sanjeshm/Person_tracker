# 🚶‍♂️ Person Detection and Tracking using YOLOv8

This project is a **Streamlit-based web application** that performs **real-time person detection and tracking** in uploaded video files using **YOLOv8**. It identifies and uniquely tracks individuals across frames, generating a downloadable output video with annotations.

---

## 🔧 Features

- Upload and preview video files (`.mp4`, `.avi`, `.mov`, `.mkv`)
- Track people using YOLOv8 with persistent object tracking
- Display unique person count
- Preview and download processed output video
- Supports YOLOv8n, v8s, and v8m weights


---

## 🗂️ Project Structure

```
person-tracking-master/
├── app.py                  # Streamlit frontend
├── tracking.py             # Core detection and tracking logic
├── yolov8n.pt              # Pretrained YOLOv8n model
├── yolov8s.pt              # Pretrained YOLOv8s model
├── yolov8m.pt              # Pretrained YOLOv8m model
├── output_videos/          # Stores output videos
├── test_videos/            # Stores testvideos
├── env/                    # (Optional) Virtual environment
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
└── .gitignore              # Git ignored files
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/Person_Tracker.git
cd Person_Tracker
```

### 2. Set Up a Virtual Environment (Optional but Recommended)

```bash
python -m venv env
source env/bin/activate  # On Windows: env\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

---

## 📦 Dependencies

Minimal dependencies are listed in `requirements.txt`. Major ones include:

- `streamlit`
- `ultralytics`
- `opencv-python`


To install manually:

```bash
pip install streamlit ultralytics opencv-python
```

---

## 🧠 Model Info

The application uses **YOLOv8** (You Only Look Once, version 8) for real-time person detection.

- Default model: `yolov8n.pt` (nano version, fastest)
- Optional: Swap to `yolov8s.pt` or `yolov8m.pt` by modifying `model_path` in `app.py`.

---

## 📹 Output

- All processed videos are saved in the `output_videos/` directory.
- Output videos contain:
  - Bounding boxes
  - Unique IDs for each person
  - Count of total unique people

---

## 🛠 Troubleshooting

- **Model not loading**: Check if YOLO weights are placed correctly in the root directory.
- **Video not uploading/playing**: Ensure supported format (`.mp4`, `.avi`, `.mov`, `.mkv`) and reasonable file size.

---
## 👣 Tracking Details

This system uses the **YOLOv8 tracking mode** to:
- Assign a **unique ID** to each person detected in the video.
- Track individuals consistently across frames using built-in tracking features of YOLOv8.
- Maintain tracking even with partial occlusion or motion (within limits of the model).

After processing:
- The total **number of unique people** detected in the entire video is displayed.
- This count is shown in the Streamlit interface after processing completes.
- The output video shows each person’s **bounding box and ID label** for visual confirmation.

The tracking logic is handled in `tracking.py` using the `model.track()` method from the `ultralytics` YOLOv8 library.

