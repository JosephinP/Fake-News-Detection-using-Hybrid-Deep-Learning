# Fake-News-Detection-using-Hybrid-Deep-Learning

Here’s a clean, professional **README.md** tailored to your project based on the uploaded code :

---

# 📰 Fake News Detection Web App

A Flask-based web application that detects whether a news article is **Real** or **Fake** using a hybrid deep learning model combining **DeBERTa** and a **Capsule Network**.

---

## 🚀 Features

* 🔍 Classifies news as **Real 🟢** or **Fake 🔴**
* 🤖 Uses **DeBERTa transformer model** for contextual understanding
* 🧠 Capsule Network layer for enhanced feature representation
* 📊 Displays prediction confidence score
* 🌐 Simple web interface using Flask

---

## 🏗️ Project Structure

```
.
├── app.py               # Main Flask application
├── best_model.pt       # Trained model weights
├── templates/
│   └── index.html      # Frontend UI
├── static/             # CSS / JS (if any)
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/fake-news-detector.git
cd fake-news-detector
```

### 2. Create virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
```

### 3. Install dependencies

```bash
pip install flask torch transformers
```

---

## 🧠 Model Architecture

The model consists of:

* **DeBERTa Base Transformer**

  * Extracts contextual embeddings from input text
* **Dropout Layer**

  * Prevents overfitting
* **Capsule Layer**

  * Captures hierarchical relationships in features
* **Fully Connected Layer**

  * Outputs classification (Real / Fake)

---

## ▶️ Usage

### Run the application

```bash
python app.py
```

### Open in browser

```
http://127.0.0.1:5000/
```

### Steps:

1. Enter a news article
2. Click **Predict**
3. View:

   * Prediction (Real / Fake)
   * Confidence score

---

## 📥 Input Format

* Accepts raw text input (news article or headline)
* Automatically tokenized using DeBERTa tokenizer
* Max length: **256 tokens**

---

## 📊 Output

* **Label**:

  * `Real News 🟢`
  * `Fake News 🔴`
* **Confidence Score**:

  * Percentage (e.g., 92.45%)

---

## 🛠️ Technologies Used

* Python
* Flask
* PyTorch
* Hugging Face Transformers

---

## 📌 Notes

* Model runs on **CPU by default**
* Ensure `best_model.pt` is present in root directory
* For better performance, GPU support can be added

---

## 🔮 Future Improvements

* Add batch prediction
* Deploy using Docker / cloud
* Improve UI/UX
* Add multilingual support
* Switch to GPU inference

---


