# 🧠 AI Image Recognition System

## Project Overview

This project is a simple one-page web application for image classification using a pre-trained model from Hugging Face Transformers.
It allows users to upload an image and receive predicted labels along with confidence scores.

To enhance interpretability, the system also integrates **Grad-CAM (Gradient-weighted Class Activation Mapping)** to visualize the regions of the image that influenced the model’s decision.

---

## Features

* Upload image (JPG, PNG)
* Display uploaded image
* Predict top-3 labels using a pre-trained model
* Show confidence scores with progress bars
* Display prediction time
* Grad-CAM visualization (model attention heatmap)
* Reset functionality
* Clean and interactive UI (Streamlit)

---

## Technologies Used

* Python
* Streamlit
* PyTorch
* Hugging Face Transformers
* OpenCV
* NumPy
* Matplotlib

---

## 🔗 GitHub Repository

https://github.com/EngrMunazza/image-classifier-app

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone <your-repo-link>
cd image-classifier-app
```

### 2. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

Then open in browser:

```
http://localhost:8501
```

---

## How It Works

1. User uploads an image
2. The image is passed to a pre-trained image classification model
3. The model returns top predictions with confidence scores
4. A CNN (ResNet50) is used to generate Grad-CAM visualization
5. The system displays:

   * Predicted labels
   * Confidence scores
   * Prediction time
   * Heatmap showing important regions

---

## 📊 Model Details

* **Classification Model:** Hugging Face Image Classification Pipeline
* **Explainability Model:** ResNet50 (used for Grad-CAM)

---

## 🎥 Demo Video

The demo video demonstrates:

* Running the application
* Uploading an image
* Displaying prediction results
* Explanation of implementation

---

## 📁 Project Structure

```
image-classifier-app/
│── app.py
│── requirements.txt
│── README.md
│── venv/
```

---

## ⚠️ Notes

* The model runs locally (no external API calls)
* Grad-CAM is applied using a CNN model for interpretability
* NumPy version is fixed (<2) for compatibility

---

## 👩‍💻 Author

Munazza Abdul Khaliq

---

## Conclusion

This project demonstrates the integration of deep learning models into an interactive application, along with explainable AI techniques to improve model transparency and user trust.
