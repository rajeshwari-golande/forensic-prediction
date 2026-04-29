# Forensic Fingerprint Analysis System

A Gradio-based web application for analyzing fingerprint images to predict blood group and gender using machine learning models.

## 📋 Project Overview

This 4th-year project implements a forensic research tool that uses deep learning to extract biometric information from fingerprint images:

- **Blood Group Prediction**: Identifies the blood type from fingerprint ridge patterns
- **Gender Classification**: Determines the gender (Male/Female) based on fingerprint characteristics

## 🏗️ Project Structure

```
application/
├── app.py                   # Main Gradio application
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── models/                 # Your trained models directory
│   ├── blood_group.h5       # Blood group prediction model
│   └── gender_model.keras   # Gender classification model
├── utils/                  # Utility modules
│   ├── __init__.py
│   ├── model_loader.py     # Model loading utilities
│   ├── predictor.py        # Prediction functions
│   └── preprocessing.py    # Image preprocessing functions
└── sample_models/          # Placeholder for sample models
```

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Install Dependencies

```bash
cd application
pip install -r requirements.txt
```

### Step 2: Place Your Models

Place your trained models in the `models/` directory:
- `blood_group.h5` - Your blood group prediction model
- `gender_model.keras` - Your gender classification model

Supported formats: `.h5` / `.keras` (Keras/TensorFlow), `.pkl` (pickle), `.joblib`

### Step 3: Run the Application Locally

```bash
python app.py
```

The application will open in your browser at `http://localhost:7860`.

## 📊 Using the Application

1. **Upload Image**: Click the file uploader in the left panel and select a fingerprint image (JPG, PNG, BMP)
2. **View Results**: The app will display predictions in two tabs:
   - **Blood Group Tab**: Shows predicted blood group with confidence scores
   - **Gender Classification Tab**: Shows predicted gender (Male/Female) with confidence score
3. **Adjust Settings**: Use the sidebar to adjust the confidence threshold

## 🔧 Configuration

### Model Paths (Environment Variables)

You can set custom model paths using environment variables:

```bash
# Windows
set BLOOD_GROUP_MODEL_PATH=C:\path\to\blood_group_model.h5
set GENDER_MODEL_PATH=C:\path\to\gender_model.h5
streamlit run app.py

# Linux/Mac
export BLOOD_GROUP_MODEL_PATH=/path/to/blood_group_model.h5
export GENDER_MODEL_PATH=/path/to/gender_model.h5
streamlit run app.py
```

### Runtime Model Path Update

Or update paths programmatically in your code:

```python
from utils.model_loader import set_model_paths

set_model_paths(
    blood_group_path="path/to/your/blood_group_model.h5",
    gender_path="path/to/your/gender_model.h5"
)
```

## 📁 Image Requirements

- **Format**: JPG, PNG, or BMP
- **Size**: Recommended 300x300 pixels or larger
- **Quality**: Clear, well-lit fingerprint images work best
- **Background**: High contrast between fingerprint and background

## 🤖 Model Integration

### Expected Model Inputs

Both models expect:
- **Input Shape**: (224, 224, 3) - Height, Width, Channels (after preprocessing)
- **Input Range**: 0.0 - 1.0 (normalized pixel values)

### Expected Model Outputs

**Blood Group Model**:
- Output: 8 class probabilities (one for each blood type)
- Classes: A+, A-, B+, B-, AB+, AB-, O+, O-

**Gender Model**:
- Output: Either single value (sigmoid) or 2 class probabilities (softmax)
- Classes: Female (0), Male (1)

## 🛠️ Customization

### Modify Blood Group Classes

Edit [utils/predictor.py](utils/predictor.py):
```python
BLOOD_GROUPS = ['A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-']
```

### Adjust Image Target Size

Edit [utils/preprocessing.py](utils/preprocessing.py):
```python
def preprocess_fingerprint(image: Image.Image, target_size: tuple = (224, 224)):
    # Change target_size as needed
```

### Change UI Styling

Modify the CSS in [app.py](app.py):
```python
st.markdown("""
    <style>
    .main {
        padding-top: 2rem;
    }
    ...
    </style>
    """, unsafe_allow_html=True)
```

## 📦 Dependencies

- **gradio** (6.13.0) - Web interface framework
- **tensorflow-cpu** (2.12.0) - Deep learning framework
- **opencv-python** (4.8.1.78) - Image processing
- **numpy** (1.26.4) - Numerical computing
- **Pillow** (12.2.0) - Image handling
- **scikit-learn** (1.8.0) - Machine learning utilities
- **pandas** (2.2.3) - Data manipulation

## 💾 Deployment

### Deploy to a Cloud Host (Recommended)

Your app is now Gradio-based and ready for hosting on a public service. The simplest options are:

- **Hugging Face Spaces** (free, easy for Gradio)
- **Render.com** (free tier for simple public apps)
- **Fly.io** or **Railway**

#### Recommended: Hugging Face Spaces

1. Create a GitHub repository for this project.
2. Push the `application/` folder to GitHub.
3. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces).
4. Choose **Gradio** as the SDK.
5. Point the Space to your GitHub repo and deploy.

Your public URL will be provided by Spaces automatically.

#### Alternative: Render

1. Create a free Render account.
2. Create a new **Web Service**.
3. Connect your GitHub repo.
4. Set the build command to:
```bash
pip install -r requirements.txt
```
5. Set the start command to:
```bash
python app.py
```
6. Leave the environment variable `PORT` as the default.

Render will give you a public URL once deployment completes.

### Deploy Locally for Testing

Run the app locally and listen on all interfaces:
```bash
python app.py
```

Then open `http://localhost:7860` locally, or from another machine use:
```bash
http://<your-ip>:7860
```

## 🐛 Troubleshooting

### Model Not Found Error
```
FileNotFoundError: Blood group model not found at: ...
```
**Solution**: Verify model paths in environment variables or `models/` directory

### Unsupported Image Format
```
ValueError: Image format not supported
```
**Solution**: Ensure you're uploading JPG, PNG, or BMP files

### Out of Memory Error
```
ResourceExhaustedError: OOM when allocating tensor
```
**Solution**: Use a smaller model or reduce input image size

### Model Load Error
```
FileNotFoundError: Can't find saved model config
```
**Solution**: Ensure models are in correct format (.h5 for Keras models)

## 📝 Notes

- Models are cached after first load for better performance
- Currently supports 8 blood group types (A+, A-, B+, B-, AB+, AB-, O+, O-)
- Gender classification predicts Male or Female
- All predictions are based on model output and should be verified in real forensic applications

## 👨‍💼 Author

4th Year Forensic Research Project

## 📄 License

Project for academic purposes

## 🔗 Resources

- [Streamlit Documentation](https://docs.streamlit.io/)
- [TensorFlow/Keras Guide](https://www.tensorflow.org/guide)
- [OpenCV Documentation](https://docs.opencv.org/)
- [Fingerprint Recognition Papers](https://scholar.google.com/)

---

**Ready to run?** Share your model paths and I can help integrate them!
