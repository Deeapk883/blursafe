import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import subprocess
import io
import time
import pandas as pd
from pathlib import Path
from typing import List, Set, Any
from PIL import Image, ImageDraw

# --- AI & Vision Libraries ---
import torch
from torchvision.ops import nms
from ultralytics import YOLO
from streamlit_image_coordinates import streamlit_image_coordinates
from streamlit_option_menu import option_menu
from pdf2image import convert_from_path
import easyocr

# --- Privacy, NLP & Synthetic Data ---
from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern
from faker import Faker

# ==============================
# 1. CONFIGURATION & CONSTANTS
# ==============================
class Config:
    """Global configuration constants."""
    APP_TITLE = "Blursafe"
    APP_ICON = "🛡️"
    
    # AI Parameters
    YOLO_IMG_SIZE_VIDEO = 640
    YOLO_IMG_SIZE_IMAGE = 1280
    NMS_IOU_FACE = 0.45
    NMS_IOU_TEXT = 0.1
    OCR_CONFIDENCE = 0.4  # ✅ MODIFICATION 3: Increased from 0.25
    
    # Document Processing
    PDF_DPI = 300
    
    # Entity Mapping
    ENTITY_MAP = {
        "Aadhaar Numbers": "INDIAN_AADHAAR",
        "PAN Numbers": "INDIAN_PAN",
        "Email Addresses": "EMAIL_ADDRESS",
        "Phone Numbers": "PHONE_NUMBER",
        "Person Names": "PERSON",
        "Credit Cards": "CREDIT_CARD",
        "Locations": "LOCATION",
        "Dates/Times": "DATE_TIME",
        "URLs": "URL",
        "IP Addresses": "IP_ADDRESS"
    }

# ==============================
# 2. PAGE CONFIG & STYLING
# ==============================
st.set_page_config(
    page_title=Config.APP_TITLE,
    page_icon=Config.APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background-color: #0f172a; color: #f1f5f9; }
    [data-testid="stSidebar"] { background-color: #1e293b; border-right: 1px solid #334155; }
    
    .stat-card {
        background: linear-gradient(145deg, #1e293b, #172033);
        padding: 25px;
        border-radius: 16px;
        border: 1px solid #334155;
        text-align: center;
        height: 100%;
        transition: all 0.3s ease;
        cursor: pointer;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .stat-card:hover {
        transform: translateY(-5px);
        border-color: #6366f1;
        box-shadow: 0 10px 30px rgba(99, 102, 241, 0.2);
    }
    .stat-icon { font-size: 42px; margin-bottom: 15px; }
    .stat-title { font-size: 22px; font-weight: 700; margin-bottom: 10px; color: #f8fafc; }
    .stat-desc { font-size: 14px; color: #94a3b8; margin-bottom: 15px; }
    .feature-list { text-align: left; font-size: 13px; color: #cbd5e1; list-style-type: none; padding: 0; }
    .feature-list li { margin: 5px 0; padding-left: 20px; position: relative; }
    .feature-list li:before { content: '✓'; position: absolute; left: 0; color: #6366f1; font-weight: bold; }

    .stButton>button {
        background: linear-gradient(90deg, #4f46e5, #6366f1);
        color: white !important; border: none; border-radius: 8px; font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ==============================
# 3. SESSION STATE & RESOURCES
# ==============================
if 'page_index' not in st.session_state: st.session_state.page_index = 0
if 'detections' not in st.session_state: st.session_state.detections = []
if 'selected_indices' not in st.session_state: st.session_state.selected_indices = set()
if 'current_image' not in st.session_state: st.session_state.current_image = None
if 'last_file_hash' not in st.session_state: st.session_state.last_file_hash = None
if 'last_text_toggle' not in st.session_state: st.session_state.last_text_toggle = False
if 'last_click_coords' not in st.session_state: st.session_state.last_click_coords = None
if 'current_doc_pages' not in st.session_state: st.session_state.current_doc_pages = []

@st.cache_resource(show_spinner="🚀 Initializing Neural Engines...")
def load_resources():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Load YOLO Models
    models = {}
    paths = {
        "face": "yolov8-face-hf.pt",
        "plate_ind": "bestind.pt",
        "plate_bikes": "bestbikes.pt",
        "plate_large": "bestlarge.pt"
    }
    
    for name, path in paths.items():
        if os.path.exists(path):
            try:
                m = YOLO(path)
                m.to(device)
                models[name] = m
            except Exception as e: 
                print(f"Error loading {name}: {e}")
                models[name] = None
        else: 
            print(f"Missing model: {path}")
            models[name] = None

    # 2. Presidio (NLP)
    try:
        analyzer = AnalyzerEngine()
        analyzer.registry.add_recognizer(PatternRecognizer(supported_entity="INDIAN_PAN", patterns=[Pattern("pan", r"\b[A-Z]{5}[0-9]{4}[A-Z]{1}\b", 0.85)]))
        analyzer.registry.add_recognizer(PatternRecognizer(supported_entity="INDIAN_AADHAAR", patterns=[Pattern("aadhaar", r"\b\d{4}\s?\d{4}\s?\d{4}\b", 0.85)]))
    except: analyzer = None

    # 3. EasyOCR
    try:
        reader = easyocr.Reader(['en'], gpu=(device == 'cuda'))
    except: reader = None

    # 4. Faker
    fake = Faker()

    return models, analyzer, reader, fake

YOLO_MODELS, ANALYZER, OCR_READER, FAKER = load_resources()

# ==============================
# 4. HELPER FUNCTIONS
# ==============================

def remove_metadata(image_pil):
    """Strips EXIF and other metadata for privacy."""
    data = list(image_pil.getdata())
    clean_img = Image.new(image_pil.mode, image_pil.size)
    clean_img.putdata(data)
    return clean_img

def get_text_detections(image: np.ndarray) -> List[List[Any]]:
    if OCR_READER is None: return []
    results = OCR_READER.readtext(image, detail=1)
    detections = []
    h, w = image.shape[:2]
    for (bbox, text, prob) in results:
        if prob < Config.OCR_CONFIDENCE: continue
        pts = np.array(bbox).astype(int)
        detections.append([
            max(0, int(pts[:, 0].min())),
            max(0, int(pts[:, 1].min())),
            min(w, int(pts[:, 0].max())),
            min(h, int(pts[:, 1].max())),
            prob, 2 # Class 2 = Text
        ])
    return detections

def detect_objects_unified(image: np.ndarray, conf: float, source_type: str = "image", include_text: bool = False) -> List[List[float]]:
    combined = []
    # Use fewer models for video to keep FPS high, all models for image
    active_models = ["face", "plate_ind"] if source_type == "video" else ["face", "plate_ind", "plate_bikes", "plate_large"]
    img_size = Config.YOLO_IMG_SIZE_IMAGE if source_type == "image" else Config.YOLO_IMG_SIZE_VIDEO
    
    for key in active_models:
        if YOLO_MODELS.get(key):
            res = YOLO_MODELS[key].predict(image, conf=conf, imgsz=img_size, verbose=False)[0]
            cls_id = 0 if key == "face" else 1
            for box in res.boxes:
                combined.append(box.xyxy[0].tolist() + [box.conf[0].item(), cls_id])
    
    if include_text:
        combined.extend(get_text_detections(image))
            
    if not combined: return []
    
    boxes = torch.tensor([d[:4] for d in combined], dtype=torch.float32)
    scores = torch.tensor([d[4] for d in combined], dtype=torch.float32)
    classes = torch.tensor([d[5] for d in combined], dtype=torch.int64)
    
    final = []
    for cls in classes.unique():
        idxs = torch.where(classes == cls)[0]
        iou = Config.NMS_IOU_TEXT if cls == 2 else Config.NMS_IOU_FACE
        keep = nms(boxes[idxs], scores[idxs], iou)
        for k in keep: final.append(combined[int(idxs[k])])
    return final

def apply_blur(image: np.ndarray, detections: List, selected_indices: Set[int], intensity: int) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    for idx, det in enumerate(detections):
        if idx not in selected_indices: continue
        x1, y1, x2, y2 = map(int, det[:4])
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            roi = out[y1:y2, x1:x2]
            k = (intensity * 2) + 1
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    return out

def merge_audio_ffmpeg(processed_path: str, original_path: str, output_path: str) -> bool:
    try:
        cmd = ['ffmpeg', '-y', '-i', processed_path, '-i', original_path, '-c:v', 'libx264', '-preset', 'fast', '-c:a', 'aac', '-map', '0:v:0', '-map', '1:a:0?', '-shortest', output_path]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except: return False

# --- MISSING FUNCTION RESTORED ---
def process_video_pipeline(input_path, output_path, conf, intensity, callback):
    """
    Reads video, applies detection/blur frame-by-frame, writes silent video,
    then calls merge_audio_ffmpeg to combine with original audio.
    """
    cap = cv2.VideoCapture(input_path)
    w = int(cap.get(3))
    h = int(cap.get(4))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Create temp silent output
    temp_silent = output_path.replace(".mp4", "_silent.mp4")
    out = cv2.VideoWriter(temp_silent, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    
    curr = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        # 1. Detect (Video Mode = Faster)
        dets = detect_objects_unified(frame, conf, source_type="video", include_text=False)
        
        # 2. Blur All (Video implies auto-blur all detected privacy objects)
        frame = apply_blur(frame, dets, set(range(len(dets))), intensity)
        
        out.write(frame)
        curr += 1
        
        # 3. Update Progress
        if callback and total > 0 and curr % 5 == 0:
            callback(curr / total)
            
    cap.release()
    out.release()
    
    # 4. Merge Audio
    success = merge_audio_ffmpeg(temp_silent, input_path, output_path)
    
    # 5. Clean intermediate
    if os.path.exists(temp_silent):
        os.remove(temp_silent)
        
    return output_path if success else temp_silent

# ==============================
# 5. UI & NAVIGATION
# ==============================
with st.sidebar:
    st.title(f"{Config.APP_ICON} Blursafe")
    st.caption("Enterprise Privacy Solution")
    
    selected_opt = option_menu(
        menu_title=None,
        options=["Dashboard", "Image Privacy", "Video Shield", "Document Shield"],
        icons=["house", "image", "camera-video", "file-earmark-lock"],
        default_index=st.session_state.page_index,
        styles={"nav-link-selected": {"background-color": "#4f46e5"}}
    )
    
    lookup = {"Dashboard": 0, "Image Privacy": 1, "Video Shield": 2, "Document Shield": 3}
    if lookup[selected_opt] != st.session_state.page_index:
        st.session_state.page_index = lookup[selected_opt]
        st.rerun()

    st.markdown("---")
    with st.expander("⚙️ Global Settings", expanded=True):
        conf_val = st.slider("AI Confidence", 0.1, 0.9, 0.35)
        blur_val = st.slider("Blur Strength", 10, 100, 30)
        
    with st.expander("📤 Export Settings"):
        export_fmt = st.selectbox("Format", ["JPG", "PNG"], index=0)
        export_quality = st.slider("Quality", 50, 100, 95)

    with st.expander("❓ Help & Tips"):
        st.markdown("""
        **Image Privacy:**
        - 🟩 Green = Face
        - 🟦 Blue = License Plate
        - 🟨 Cyan = Text
        - 🟥 Red Box = Selected for Blurring
        
        **Video Shield:**
        - Automatically processes faces & plates.
        - Preserves original audio.
        
        **Document Shield:**
        - Use 300 DPI scans for best results.
        - Select specific PII types to redact.
        """)

# ==============================
# 6. PAGES
# ==============================

# --- DASHBOARD ---
if st.session_state.page_index == 0:
    st.title(f"Welcome to {Config.APP_TITLE}")
    st.markdown("---")
    
    c1, c2, c3 = st.columns(3)
    
    def card(icon, title, desc, features, target_page):
        st.markdown(f'''
        <div class="stat-card">
            <div>
                <div class="stat-icon">{icon}</div>
                <div class="stat-title">{title}</div>
                <div class="stat-desc">{desc}</div>
                <ul class="feature-list">
                    {''.join(f'<li>{f}</li>' for f in features)}
                </ul>
            </div>
        </div>
        ''', unsafe_allow_html=True)
        if st.button(f"Launch {title}", key=title):
            st.session_state.page_index = target_page
            st.rerun()

    with c1: card("📸", "Image Privacy", "Multi-Model Protection", ["4 YOLO Models (Face + Plates)", "Text Detection (OCR)", "Selective Redaction", "Metadata Scrubbing"], 1)
    with c2: card("🎬", "Video Shield", "Automated Redaction", ["Frame-by-Frame Analysis", "Audio Preservation", "H.264 Encoding", "Processing Stats"], 2)
    with c3: card("📄", "Document Shield", "Smart PII Redaction", ["High-Res OCR Engine", "Selectable Entity Types", "Multi-Page PDF Support", "Text Scrubber"], 3)

# --- IMAGE PRIVACY ---
elif st.session_state.page_index == 1:
    st.title("📸 Image Privacy")
    
    c_ctrl, c_view = st.columns([1, 2])
    
    with c_ctrl:
        st.subheader("Input")
        u_file = st.file_uploader("Upload Image", type=['jpg', 'png', 'jpeg'])
        
        st.subheader("Controls")
        mode = st.radio("Mode", ["Blur All", "Selective Blur"])
        inc_text = st.checkbox("Include Text (OCR)", value=False)
        
        # Reset Logic
        should_reset = False
        if u_file and hash(u_file.name) != st.session_state.last_file_hash:
            st.session_state.last_file_hash = hash(u_file.name)
            file_bytes = np.asarray(bytearray(u_file.read()), dtype=np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            st.session_state.current_image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            should_reset = True
        
        if inc_text != st.session_state.last_text_toggle:
            st.session_state.last_text_toggle = inc_text
            should_reset = True
            
        if should_reset:
            st.session_state.detections = []
            st.session_state.selected_indices = set()
            st.session_state.last_click_coords = None

    with c_view:
        if st.session_state.current_image is not None:
            # 1. Detect
            if not st.session_state.detections:
                with st.spinner("Scanning image..."):
                    st.session_state.detections = detect_objects_unified(
                        st.session_state.current_image, conf_val, "image", inc_text
                    )
                    if mode == "Blur All": 
                        st.session_state.selected_indices = set(range(len(st.session_state.detections)))

            # 2. Draw Visualization
            viz = st.session_state.current_image.copy()
            for idx, det in enumerate(st.session_state.detections):
                cls = int(det[5])
                # Color Logic: Selected=Red, Face=Green, Plate=Blue, Text=Cyan
                if idx in st.session_state.selected_indices: color = (255, 50, 50)
                elif cls == 0: color = (0, 255, 0)
                elif cls == 1: color = (0, 150, 255)
                else: color = (0, 255, 255)
                
                x1, y1, x2, y2 = map(int, det[:4])
                cv2.rectangle(viz, (x1,y1), (x2,y2), color, 3)

            # 3. Summary Panel
            st.markdown("### 🔍 Detection Summary")
            s_col1, s_col2, s_col3 = st.columns(3)
            
            faces = [i for i, d in enumerate(st.session_state.detections) if d[5]==0]
            plates = [i for i, d in enumerate(st.session_state.detections) if d[5]==1]
            texts = [i for i, d in enumerate(st.session_state.detections) if d[5]==2]
            
            sel_faces = len(set(faces).intersection(st.session_state.selected_indices))
            sel_plates = len(set(plates).intersection(st.session_state.selected_indices))
            sel_texts = len(set(texts).intersection(st.session_state.selected_indices))
            
            s_col1.metric("Faces", len(faces), f"{sel_faces} selected")
            s_col2.metric("Plates", len(plates), f"{sel_plates} selected")
            s_col3.metric("Text Regions", len(texts), f"{sel_texts} selected")

            # 4. Legend
            st.markdown("""
            <div style="display: flex; gap: 15px; font-size: 12px; margin-bottom: 10px;">
                <div><span style="color: #00ff00;">■</span> Face</div>
                <div><span style="color: #0096ff;">■</span> Plate</div>
                <div><span style="color: #00ffff;">■</span> Text</div>
                <div><span style="color: #ff3232;">■</span> Selected</div>
            </div>
            """, unsafe_allow_html=True)

            # 5. Interaction
            if mode == "Selective Blur":
                val = streamlit_image_coordinates(Image.fromarray(viz), key="coords")
                if val and val != st.session_state.last_click_coords:
                    st.session_state.last_click_coords = val
                    cx, cy = val['x'], val['y']
                    for idx, det in enumerate(st.session_state.detections):
                        x1, y1, x2, y2 = map(int, det[:4])
                        if x1 < cx < x2 and y1 < cy < y2:
                            if idx in st.session_state.selected_indices: st.session_state.selected_indices.remove(idx)
                            else: st.session_state.selected_indices.add(idx)
                            st.rerun()
            else:
                st.image(viz, use_container_width=True)

            # 6. Quick Actions & Details
            with st.expander("🛠️ Quick Actions & Details"):
                qa_c1, qa_c2, qa_c3 = st.columns(3)
                if qa_c1.button("Select Faces"): 
                    st.session_state.selected_indices.update(faces); st.rerun()
                if qa_c2.button("Select Plates"): 
                    st.session_state.selected_indices.update(plates); st.rerun()
                if qa_c3.button("Clear All"): 
                    st.session_state.selected_indices.clear(); st.rerun()
                
                if st.checkbox("Show Detection Data Table"):
                    data = [{"ID": i, "Type": ["Face","Plate","Text"][int(d[5])], "Conf": f"{d[4]:.2%}", "Selected": i in st.session_state.selected_indices} for i,d in enumerate(st.session_state.detections)]
                    st.dataframe(pd.DataFrame(data), use_container_width=True)

            # 7. Apply
            if st.button("🔒 Apply Privacy Shield", type="primary"):
                res = apply_blur(st.session_state.current_image, st.session_state.detections, st.session_state.selected_indices, blur_val)
                # Privacy: Remove Metadata
                res_pil = remove_metadata(Image.fromarray(res))
                st.image(res_pil, caption="Protected Result")
                
                buf = io.BytesIO()
                img_format = "JPEG" if export_fmt == "JPG" else "PNG"
                res_pil.save(buf, format=img_format, quality=export_quality)
                
                st.download_button(f"⬇️ Download {img_format}", buf.getvalue(), f"safe_image.{export_fmt.lower()}", f"image/{export_fmt.lower()}")

# --- VIDEO SHIELD ---
elif st.session_state.page_index == 2:
    st.title("🎬 Video Shield")
    v_f = st.file_uploader("Upload Video", type=['mp4', 'avi', 'mov'])
    
    if v_f:
        # Save temp to analyze
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(v_f.read())
        tfile.close()
        
        # 1. Video Info Display
        cap = cv2.VideoCapture(tfile.name)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = frames / fps if fps > 0 else 0
        
        st.markdown("### 📼 Video Information")
        i1, i2, i3, i4 = st.columns(4)
        i1.metric("Duration", f"{duration:.1f}s")
        i2.metric("Resolution", f"{w}x{h}")
        i3.metric("FPS", f"{int(fps)}")
        i4.metric("Total Frames", frames)
        
        ret, frame = cap.read()
        if ret:
            st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption="First Frame Preview", width=350)
        cap.release()
        
        est_time = frames * 0.08 # Approx 0.08s per frame on T4 GPU
        st.info(f"⏱️ Estimated Processing Time: ~{est_time:.0f} seconds")

        if st.button("▶️ Start Processing", type="primary"):
            # Create Unique Output File
            out_tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            out_path = out_tfile.name
            out_tfile.close()
            
            bar = st.progress(0)
            stats_ph = st.empty()
            start_time = time.time()
            
            # Update Function with Stats
            def update_ui(progress):
                bar.progress(progress)
                elapsed = time.time() - start_time
                if progress > 0:
                    total_estimated = elapsed / progress
                    remaining = total_estimated - elapsed
                    current_fps = (frames * progress) / elapsed
                    stats_ph.markdown(f"""
                    **Progress:** {progress:.1%}  |  **Elapsed:** {elapsed:.1f}s  |  **Remaining:** {remaining:.1f}s  |  **Speed:** {current_fps:.1f} FPS
                    """)

            try:
                # CALLING THE MISSING FUNCTION HERE
                res = process_video_pipeline(tfile.name, out_path, conf_val, blur_val, update_ui)
                st.success("✅ Processing Complete!")
                
                # Fix: Read bytes to memory
                with open(res, 'rb') as f:
                    video_bytes = f.read()
                
                st.video(video_bytes)
                st.download_button("⬇️ Download Protected Video", video_bytes, "redacted.mp4", "video/mp4")
                
                # Cleanup output
                if os.path.exists(res): os.remove(res)
                
            except Exception as e:
                st.error(f"Processing Error: {e}")
            finally:
                if os.path.exists(tfile.name): os.remove(tfile.name)

# --- DOCUMENT SHIELD ---
elif st.session_state.page_index == 3:
    st.title("📄 Smart Document Shield")
    
    tab_doc, tab_text = st.tabs(["📄 Document Redaction", "📝 Text Scrubber"])
    
    with tab_doc:
        c_set, c_prev = st.columns([1, 2])
        
        with c_set:
            st.subheader("Configuration")
            # ✅ MODIFICATION 1: Update defaults for better out-of-the-box detection
            selected_keys = st.multiselect(
                "Select Data to Redact:",
                options=list(Config.ENTITY_MAP.keys()),
                default=[
                    "Person Names",
                    "Aadhaar Numbers", 
                    "PAN Numbers", 
                    "Email Addresses", 
                    "Phone Numbers",
                    "Credit Cards",
                    "Locations"
                ]
            )
            target_entities = [Config.ENTITY_MAP[k] for k in selected_keys]
            
            # ✅ MODIFICATION 5: Add visual feedback for entity selection
            if selected_keys:
                st.success(f"✅ Will scan for: {', '.join(selected_keys)}")
            else:
                st.warning("⚠️ No entities selected - nothing will be redacted!")

            d_file = st.file_uploader("Upload PDF/Image", type=['pdf', 'jpg', 'png'])
        
        if d_file:
            if st.button("🔍 Scan & Redact", type="primary"):
                with st.spinner("Analyzing document..."):
                    if d_file.name.lower().endswith('.pdf'):
                        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tf:
                            tf.write(d_file.getvalue()); tf.flush()
                            images = convert_from_path(tf.name, dpi=Config.PDF_DPI)
                            st.session_state.current_doc_pages = [np.array(img) for img in images]
                    else:
                        fbytes = np.asarray(bytearray(d_file.getvalue()), dtype=np.uint8)
                        img = cv2.imdecode(fbytes, cv2.IMREAD_COLOR)
                        st.session_state.current_doc_pages = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB)]
                    
                    redacted_pages = []
                    total_redactions = 0
                    bar = st.progress(0)
                    
                    # ✅ MODIFICATIONS 2 & 4: Replaced entire redaction loop with the reliable workflow
                    for i, page_img in enumerate(st.session_state.current_doc_pages):
                        if OCR_READER and ANALYZER:
                            # 1. Upscale the working image if it's small
                            h, w = page_img.shape[:2]
                            working_img = page_img.copy()
                            if w < 1600:
                                scale = 1600 / w
                                working_img = cv2.resize(
                                    page_img, 
                                    (1600, int(h * scale)), 
                                    interpolation=cv2.INTER_CUBIC
                                )
                            
                            # 2. OCR on the (potentially upscaled) image
                            results = OCR_READER.readtext(working_img)
                            out_img = np.array(working_img)
                            
                            # 3. Analyze text and redact directly on the numpy array
                            for (bbox, text, conf) in results:
                                # Use the globally configured confidence
                                if conf < Config.OCR_CONFIDENCE: 
                                    continue
                                
                                if ANALYZER.analyze(text=text, language='en', entities=target_entities):
                                    pts = np.array(bbox).astype(int)
                                    
                                    # No coordinate scaling needed as we draw on the same image we OCR'd
                                    x_min, y_min = pts[:, 0].min(), pts[:, 1].min()
                                    x_max, y_max = pts[:, 0].max(), pts[:, 1].max()
                                    
                                    # Use OpenCV to draw a filled black rectangle
                                    cv2.rectangle(
                                        out_img, 
                                        (x_min, y_min), 
                                        (x_max, y_max), 
                                        (0, 0, 0),  # Black color
                                        -1          # -1 thickness fills the rectangle
                                    )
                                    total_redactions += 1
                            
                            # 4. Convert the final numpy array to a PIL Image for display/saving
                            redacted_pages.append(Image.fromarray(out_img))
                        bar.progress((i + 1) / len(st.session_state.current_doc_pages))
                    
                    st.session_state.redacted_doc_result = redacted_pages
                    st.session_state.redaction_count = total_redactions

        # Display Results Area (Persistent)
        if 'redacted_doc_result' in st.session_state and st.session_state.redacted_doc_result:
            with c_prev:
                res_pages = st.session_state.redacted_doc_result
                st.subheader(f"Preview ({len(res_pages)} pages)")
                
                # Pagination
                if len(res_pages) > 1:
                    page_idx = st.slider("Page Navigation", 1, len(res_pages), 1) - 1
                else:
                    page_idx = 0
                
                st.image(res_pages[page_idx], caption=f"Redacted Page {page_idx+1}", use_container_width=True)
                
                # Stats & Download
                st.success(f"✅ Completed with {st.session_state.redaction_count} redactions.")
                
                buf = io.BytesIO()
                if len(res_pages) > 1 or (d_file and d_file.name.endswith('.pdf')):
                    res_pages[0].save(buf, format="PDF", save_all=True, append_images=res_pages[1:])
                    ext, mime = "pdf", "application/pdf"
                else:
                    res_pages[0].save(buf, format="JPEG")
                    ext, mime = "jpg", "image/jpeg"
                    
                st.download_button(f"⬇️ Download Redacted {ext.upper()}", buf.getvalue(), f"redacted.{ext}", mime)

    with tab_text:
        st.subheader("Text Scrubber")
        raw_text = st.text_area("Paste sensitive text here...", height=200)
        
        if raw_text and st.button("✨ Scrub Text"):
            def scrub(text):
                if not ANALYZER or not FAKER: return text
                # Use user-selected entities from the other tab logic, or default list
                targets = ["PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS", "INDIAN_PAN", "INDIAN_AADHAAR", "CREDIT_CARD", "LOCATION"]
                results = ANALYZER.analyze(text=text, language='en', entities=targets)
                results.sort(key=lambda x: x.start, reverse=True)
                for res in results:
                    rep = f"<{res.entity_type}>"
                    if res.entity_type == "PERSON": rep = FAKER.name()
                    elif res.entity_type == "PHONE_NUMBER": rep = FAKER.phone_number()
                    elif res.entity_type == "EMAIL_ADDRESS": rep = FAKER.email()
                    elif res.entity_type == "LOCATION": rep = FAKER.city()
                    text = text[:res.start] + rep + text[res.end:]
                return text
            
            with st.spinner("Anonymizing..."):
                out = scrub(raw_text)
                st.subheader("Cleaned Result")
                st.code(out, language=None)
                st.download_button("⬇️ Copy/Download", out, "clean.txt")