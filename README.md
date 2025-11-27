# 🛡️ Blursafe - Enterprise Privacy Protection Solution

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-active-success.svg)

**Blursafe** is an AI-powered privacy protection application that automatically detects and redacts sensitive information from images, videos, and documents. Built with state-of-the-art computer vision and NLP models, it provides enterprise-grade privacy protection with an intuitive Streamlit interface.

## ✨ Features

### 📸 Image Privacy
- **Multi-Model Detection**: Uses 4 specialized YOLO models for comprehensive detection
  - Face detection (YOLOv8)
  - License plate detection (Indian, bikes, large vehicles)
- **OCR Text Detection**: Detects and redacts text regions in images
- **Selective Redaction**: Interactive mode to choose specific detections to blur
- **Metadata Scrubbing**: Removes EXIF and other metadata for complete privacy
- **Export Options**: Customizable format (JPG/PNG) and quality settings

### 🎬 Video Shield
- **Frame-by-Frame Analysis**: Automated detection and blurring of faces and license plates
- **Audio Preservation**: Maintains original audio track using FFmpeg
- **H.264 Encoding**: Efficient video encoding with quality preservation
- **Real-time Statistics**: Processing progress with FPS and time estimates
- **Batch Processing**: Handles videos of any length with progress tracking

### 📄 Document Shield
- **Smart PII Detection**: Powered by Microsoft Presidio for intelligent entity recognition
- **High-Resolution OCR**: Uses EasyOCR with 300 DPI processing for accurate text extraction
- **Multi-Entity Support**: Detects and redacts:
  - Person names
  - Aadhaar numbers (Indian national ID)
  - PAN numbers (Indian tax ID)
  - Email addresses
  - Phone numbers
  - Credit card numbers
  - Locations
  - Dates/times
  - URLs
  - IP addresses
- **Multi-Page PDF Support**: Process entire PDF documents
- **Text Scrubber**: Anonymize raw text with synthetic data generation

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- **GPU (CUDA) highly recommended** - While the application can run on CPU, GPU is essential for practical performance
- FFmpeg (for video processing)

> ⚠️ **Important**: This application is designed to work best with GPU acceleration. Video processing and real-time image analysis can be extremely slow on CPU-only systems. If you don't have a GPU, see the [Google Colab section](#-running-on-google-colab) below.

### Install FFmpeg
**Windows:**
```bash
choco install ffmpeg
```

**Linux:**
```bash
sudo apt-get install ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

### Install Dependencies
```bash
pip install -r requirement.txt
```

### Download YOLO Models
The application requires the following pre-trained YOLO models. Place them in the project root directory:

1. `yolov8-face-hf.pt` - Face detection model
2. `bestind.pt` - Indian license plate detection
3. `bestbikes.pt` - Bike/motorcycle plate detection
4. `bestlarge.pt` - Large vehicle plate detection

> **Note**: Contact the repository maintainer for model weights or train your own using YOLOv8.

### Download Spacy Language Model
```bash
python -m spacy download en_core_web_sm
```

## 📖 Usage

### Running the Application
```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

### Using the Dashboard
1. **Navigate Modules**: Use the sidebar to switch between Image Privacy, Video Shield, and Document Shield
2. **Configure Settings**: Adjust AI confidence and blur strength in the sidebar
3. **Process Media**: Upload files and use the interactive controls for processing

### Image Privacy Workflow
1. Upload an image (JPG, PNG, JPEG)
2. Choose between "Blur All" or "Selective Blur" mode
3. Optionally enable text detection (OCR)
4. In selective mode, click on detected regions to toggle selection
5. Click "Apply Privacy Shield" to process
6. Download the protected image

### Video Shield Workflow
1. Upload a video file (MP4, AVI, MOV)
2. Review video information and estimated processing time
3. Click "Start Processing"
4. Monitor real-time progress with FPS statistics
5. Download the protected video with preserved audio

### Document Shield Workflow
1. Select entity types to redact from the dropdown
2. Upload a PDF or image document
3. Click "Scan & Redact" to process
4. Navigate through pages if multi-page document
5. Download the redacted document

## 💻 Running on Google Colab

If you don't have a local GPU, you can run Blursafe on Google Colab for free GPU access:

### Setup Instructions

1. **Open Google Colab**: Go to [colab.research.google.com](https://colab.research.google.com)

2. **Enable GPU**:
   - Go to `Runtime` → `Change runtime type`
   - Select `T4 GPU` or `A100 GPU` (if available)
   - Click `Save`

3. **Install Dependencies**:
```python
# Install system dependencies
!apt-get update
!apt-get install -y ffmpeg

# Clone repository (or upload files)
!git clone <your-repo-url>
%cd blursafe

# Install Python dependencies
!pip install -q -r requirement.txt
!python -m spacy download en_core_web_sm
```

4. **Upload Model Files**:
```python
from google.colab import files
# Upload the 4 YOLO model files (.pt)
uploaded = files.upload()
```

5. **Run Streamlit**:
```python
# Install pyngrok for public URL
!pip install -q pyngrok

# Set up ngrok tunnel
from pyngrok import ngrok
!streamlit run app.py &>/dev/null&

# Get public URL
public_url = ngrok.connect(8501)
print(f"Your app is live at: {public_url}")
```

6. **Access the App**: Click on the generated ngrok URL to access your Blursafe instance

### Colab Tips
- **Session Duration**: Free Colab sessions last ~12 hours, then you'll need to restart
- **GPU Quota**: Free tier has limited GPU hours per week
- **File Persistence**: Upload models each session or save to Google Drive
- **Performance**: Colab T4 GPU processes video at ~15-20 FPS


## 🏗️ Project Structure
```
blursafe/
├── app.py                  # Main Streamlit application
├── requirement.txt         # Python dependencies
├── installs.txt           # Additional installation notes
├── yolov8-face-hf.pt      # Face detection model
├── bestind.pt             # Indian plate detection model
├── bestbikes.pt           # Bike plate detection model
├── bestlarge.pt           # Large vehicle plate detection model
└── README.md              # This file
```

## 🛠️ Technical Stack

### AI/ML Frameworks
- **PyTorch**: Deep learning framework
- **Ultralytics YOLOv8**: Object detection
- **EasyOCR**: Optical character recognition
- **Microsoft Presidio**: PII detection and anonymization
- **Faker**: Synthetic data generation

### Computer Vision
- **OpenCV**: Image and video processing
- **PIL/Pillow**: Image manipulation
- **pdf2image**: PDF to image conversion

### Web Framework
- **Streamlit**: Interactive web interface
- **streamlit-image-coordinates**: Interactive image clicking
- **streamlit-option-menu**: Enhanced navigation menu

## ⚙️ Configuration

### Global Settings (Sidebar)
- **AI Confidence**: Detection threshold (0.1 - 0.9, default: 0.35)
- **Blur Strength**: Gaussian blur intensity (10 - 100, default: 30)
- **Export Format**: JPG or PNG
- **Export Quality**: Compression quality (50 - 100, default: 95)

### Advanced Configuration
Edit `Config` class in `app.py`:
```python
class Config:
    YOLO_IMG_SIZE_VIDEO = 640     # Image size for video processing
    YOLO_IMG_SIZE_IMAGE = 1280    # Image size for image processing
    NMS_IOU_FACE = 0.45           # NMS IoU threshold for faces
    NMS_IOU_TEXT = 0.1            # NMS IoU threshold for text
    OCR_CONFIDENCE = 0.4          # OCR confidence threshold
    PDF_DPI = 300                 # PDF conversion DPI
```

## 🎨 Color Legend

### Image Privacy Detection
- 🟩 **Green**: Face detection
- 🟦 **Blue**: License plate detection
- 🟨 **Cyan**: Text region detection
- 🟥 **Red**: Selected for blurring

## 📊 Performance

### Processing Speeds (Approximate)
- **Image Processing**: 1-3 seconds per image (depending on resolution)
- **Video Processing**: ~0.08 seconds per frame (T4 GPU)
- **Document Processing**: 2-5 seconds per page (300 DPI)

### Hardware Requirements
- **Minimum**: 8GB RAM, CPU-only processing
- **Recommended**: 16GB RAM, NVIDIA GPU with 6GB+ VRAM
- **Optimal**: 32GB RAM, NVIDIA GPU with 12GB+ VRAM

## 🔒 Privacy Features

1. **Local Processing**: All processing happens locally, no data is sent to external servers
2. **Metadata Removal**: Automatically strips EXIF and other metadata from processed images
3. **Secure Deletion**: Temporary files are securely deleted after processing
4. **No Storage**: Uploaded files are not permanently stored

## 🐛 Troubleshooting

### Common Issues

**Models not loading:**
- Ensure all `.pt` model files are in the project root directory
- Check file permissions

**FFmpeg not found:**
- Verify FFmpeg is installed: `ffmpeg -version`
- Add FFmpeg to system PATH

**CUDA out of memory:**
- Reduce `YOLO_IMG_SIZE_VIDEO` and `YOLO_IMG_SIZE_IMAGE` values
- Process smaller video resolutions
- Use CPU-only mode (automatic fallback)

**OCR not detecting text:**
- Increase image DPI for document processing
- Adjust `OCR_CONFIDENCE` threshold
- Ensure good image quality and contrast

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Ultralytics**: YOLOv8 object detection framework
- **Microsoft**: Presidio PII detection library
- **JaidedAI**: EasyOCR text recognition
- **Streamlit**: Web application framework

## 👨‍💻 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📧 Contact

For questions, issues, or support, please open an issue on GitHub.

## 🔄 Version History

### v1.0.0 (Current)
- Initial release
- Image, video, and document privacy protection
- Multi-model YOLO detection
- PII detection and redaction
- Interactive Streamlit UI

---

**Made with ❤️ for privacy protection**
