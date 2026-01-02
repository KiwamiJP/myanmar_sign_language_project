Myanmar Sign Language to Text
Real-time hand gesture recognition for Myanmar Sign Language using computer vision. Converts webcam hand signs to text for deaf communication.

🎯 Features
✅ Real-time webcam detection

✅ OpenCV hand tracking (M1 Mac compatible)

✅ Neural network classifier

✅ TensorFlow model (.keras format)

✅ Live confidence scores

✅ Expandable (add new signs easily)

📁 Project Structure
text
myanmar_sign_language_project/
├── 01_data_collection/           # Record hand signs
│   ├── collect_data_opencv.py
│   └── collect_nohand_data.py
├── 02_data_preprocessing/        # Extract features → CSV
│   └── preprocess.py
├── 03_training/                  # Train neural network
│   └── train_model.py
├── 04_testing/                   # Real-time webcam test
│   └── real_time_test.py
├── 05_deployment/                # Web app (future)
│   └── app.py
├── datasets/
│   ├── raw_videos/               # JPG + JSON (recorded)
│   └── processed/                # training_data.csv
├── models/                       # Trained models + scaler
│   ├── hello_oneclass_model.keras
│   ├── hello_oneclass_model.h5
│   ├── scaler_mean.npy
│   └── scaler_scale.npy
├── requirements.txt
├── README.md                     # This file
└── venv311/                      # Python 3.11 env
🛠️ Quick Start
Prerequisites

macOS (M1/M2/M3)

Python 3.11 (Homebrew: brew install python@3.11)

1. Clone & Setup

bash
git clone <your-repo>
cd myanmar_sign_language_project
python3.11 -m venv venv311
source venv311/bin/activate
pip install -r requirements.txt
2. Collect Data (Hello Sign)

bash
python 01_data_collection/collect_data_opencv.py
Press ENTER → Record 20 "hello" waves

Press SPACE when hand detected

3. Preprocess

bash
python 02_data_preprocessing/preprocess.py
Creates datasets/processed/training_data.csv

4. Train Model

bash
python 03_training/train_model.py
Creates models/hello_oneclass_model.keras

5. Real-time Test

bash
python 04_testing/real_time_test.py
Webcam opens! Wave hello → See "HELLO" 🟢

🎮 Usage
text
Hide hands     → "no_sign"
Random fist    → "hand" 🟠
Wave hello 👋  → "HELLO" 🟢
Confidence: 0.92
Recent HELLOs: 5/5
🧠 How It Works
text
1. OpenCV detects skin → Hand contours
2. Extract 84 features (bbox, center, area)
3. Neural net predicts "hello-ness" (0.0-1.0)
4. >0.85 confidence → "HELLO"
Architecture:

text
Input (84 features) → Dense(64) → Dropout → Dense(32) → Sigmoid(1)
📈 Adding New Signs
Record new sign (modify collect_data_opencv.py sign list)

Re-preprocess → Multi-class CSV

Re-train → Multi-class model

Test → Recognizes multiple signs

🚀 Production Deployment
Streamlit Web App

bash
pip install streamlit
streamlit run 05_deployment/app.py
Docker

text
FROM python:3.11-slim
COPY . /app
WORKDIR /app
RUN pip install -r requirements.txt
CMD ["streamlit", "run", "05_deployment/app.py"]
🔧 Troubleshooting
Issue	Solution
No module cv2	pip install opencv-python
MediaPipe errors	Use OpenCV version (provided)
.keras load fail	Re-run training script
Always "HELLO"	Lower confidence_threshold to 0.95
No hand detection	Better lighting, plain background
📊 Dataset Format
Raw JSON example:

json
{
  "sign": "hello",
  "hand_bbox": {"x": 450, "y": 200, "w": 150, "h": 180},
  "hand_center": {"x": 525, "y": 290},
  "area": 12500.5
}
Training CSV:

text
feature_0,feature_1,...,feature_83,label
450,200,150,180,525,290,12500,...,hello
🤝 Contributing
Fork repository

Add new signs to collect_data_opencv.py

Record data (20+ samples per sign)

Re-train → Update model

PR with new signs!

📄 License
MIT License - Free for commercial/personal use.

🙏 Acknowledgments
Built with OpenCV, TensorFlow, scikit-learn

Inspired by Myanmar deaf community needs

Thanks to contributors!

⭐ Star if helpful! 👋✨