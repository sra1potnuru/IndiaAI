# 🧠 UniFace: AI-Powered Facial Deduplication System

## 🔍 Overview
**UniFace** is a lightweight, AI-powered **facial recognition and deduplication** Streamlit app designed to detect whether an uploaded image already exists in a database.  
It leverages **InsightFace’s Buffalo_L model** to extract facial embeddings and performs **cosine similarity** comparison for matching.

If a new face doesn’t match any existing entries, it automatically **adds the new embedding and name** to the in-memory database.

---

## ⚙️ Features
- 🔹 Upload a face image and enter the person’s name  
- 🔹 Check if the face already exists in the database  
- 🔹 Automatically add new faces if no match found  
- 🔹 Real-time similarity scoring  
- 🔹 Adjustable similarity threshold (80–99%)  
- 🔹 Powered by GPU (CUDA) for faster inference  

---

## 🧩 Tech Stack
| Component | Description |
|------------|-------------|
| **Streamlit** | Web framework for rapid UI development |
| **InsightFace (Buffalo_L)** | Facial recognition model |
| **scikit-learn** | Cosine similarity calculation |
| **Pillow (PIL)** | Image processing |
| **NumPy** | Numerical operations |

---

## 🖥️ Setup Instructions

### 1️⃣ Clone this repository
```bash
git clone https://github.com/yourusername/uniface.git
cd uniface
```

### 2️⃣ Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate   # For Linux/Mac
venv\Scripts\activate      # For Windows
```

### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

If you don’t have a `requirements.txt`, use:
```bash
pip install streamlit insightface scikit-learn pillow numpy
```

---

## 🚀 Run the Application Locally
```bash
streamlit run app.py
```

Then open the link displayed in your terminal (e.g.,  
👉 `http://localhost:8501`)

---

## 📁 File Structure
```
uniface/
│
├── app.py                 # Main Streamlit application
├── README.md              # Documentation
├── requirements.txt        # Dependencies list

```

---

## 💡 How It Works
1. The user uploads a photo and provides a name.  
2. The system uses **InsightFace Buffalo_L** to extract the face embedding.  
3. It compares this embedding with the existing database using **cosine similarity**.  
4. If similarity ≥ threshold → Match found ✅  
   Else → The new face is automatically added to the database 🆕  

---

## ⚠️ Notes
- Currently, the database is stored **in memory** using `st.session_state`.  
  Restarting the app clears all saved entries.  
- To make it persistent, you can easily extend it to save and load data using a `.pkl` file.  
- Works best on systems with **GPU (CUDA)** support, but also runs on CPU.

---

## 🧑‍💻 Example Use Case
This tool can be used for:
- Preventing duplicate entries in ID systems  
- Managing attendance systems  
- Creating unique identity registries  
- Rapid prototyping for AI-based verification systems  

---