# 🧠 Sepsis Early Detection & Monitoring System

An end-to-end machine learning system designed to predict and monitor sepsis risk in ICU patients using physiological time-series data.

---

## 🚀 Problem Statement

Sepsis is a life-threatening medical condition that requires early detection.  
Delayed diagnosis can lead to severe complications or death.

Our goal was to build a system that:
- Predicts sepsis as early as possible  
- Minimizes missed cases (high recall)  
- Provides a practical, usable interface for monitoring patients  

---

## 🧠 Solution Overview

We developed a complete ML pipeline along with an interactive dashboard:

- Custom-trained machine learning model (no pretrained models)  
- Feature engineering from ICU time-series data  
- Real-time prediction system  
- Patient monitoring interface with visual insights  

---

## 🔬 Model Workflow

### 1. Data Loading
- Input data provided as .psv files (ICU patient records)  
- Each file contains time-series medical data  

### 2. Data Preprocessing
- Missing values handled using forward fill and backward fill  
- Remaining missing values replaced with 0  
- Ensures consistent and stable input  

### 3. Feature Engineering
- Mean, Max, Min  
- Standard Deviation  
- Trend (change over time)  
- Early-stage averages  
- Range (max - min)  

### 4. Model Training
- Algorithm: Random Forest Classifier  
- Trained from scratch on provided dataset  
- No pretrained models used  
- Class imbalance handled using class weights  

### 5. Prediction Logic
- Model outputs probability:
  prob = model.predict_proba(X)[0][1]
- Converted into risk percentage  

### 6. Threshold Tuning
- Threshold set to 0.25  
- Improves recall and early detection  

---

## 📊 Final Model Performance (Actual Results)

Accuracy: 0.9575  
Precision: 0.7778  
Recall (Sensitivity): 0.7568 ⭐  
F1 Score: 0.7671  
ROC-AUC: 0.9631  
Inference Time: 0.00013 sec  

---

## 📌 Confusion Matrix

[[360   3]  
 [ 10  27]]

- True Negatives: 360  
- False Positives: 3  
- False Negatives: 10  
- True Positives: 27  

---

## 🎯 Interpretation

- Detects ~75% of sepsis cases  
- Very low false positives  
- Balanced performance (F1 ~0.76)  
- Strong class separation (ROC-AUC ~0.96)  

---

## ⚖️ Design Decisions

We prioritized Recall (Sensitivity):

Missing a sepsis case is more critical than raising a false alarm.

To achieve this:
- Lowered threshold to 0.25  
- Used class weighting  
- Focused on temporal feature engineering  

---

## 💻 GUI (Streamlit Dashboard)

### Features

- Upload patient data (.psv files)  
- Supports multiple files for the same patient (history tracking)  
- Displays current sepsis risk (%)  
- Adjustable threshold slider  
- Shows prediction (High / Low Risk)  

---

## 📈 Visualization

- 2×2 grid of vital signs:
  - Heart Rate (HR)  
  - Temperature (Temp)  
  - Oxygen Saturation (O2Sat)  
  - Blood Pressure (SBP)  

- Risk progression over time  
- Highlights abnormal values  

---

## 🩺 Clinical Recommendations

Based on risk level:

- Critical → Immediate intervention  
- High → Close monitoring  
- Moderate → Regular observation  
- Low → Stable condition  

---

## 🧠 Technologies Used

- Python  
- Pandas, NumPy  
- Scikit-learn  
- Matplotlib  
- Streamlit  

---

## 📁 Project Structure

sepsis_project/
│
├── data/
├── src/
│   ├── preprocess.py
│   ├── feature_engineering.py
│   ├── data_loader.py
│   ├── train.py
│   ├── evaluate.py
│
├── app.py
├── model.pkl
├── requirements.txt
├── outputs/
└── README.txt

---

## 🚀 How to Run

Train model:
python -m src.train  

Evaluate model:
python -m src.evaluate  

Run GUI:
streamlit run app.py  

---

## 📊 Outputs

Stored in outputs folder:
- metrics.txt  
- roc_curve.png  
- confusion_matrix.png  

---

## 🩺 Clinical Value

- Early detection of sepsis risk  
- Continuous monitoring of patient condition  
- Supports timely clinical intervention  

---

## ⚠️ Disclaimer

This system is for educational purposes only and should not replace professional medical advice.

---

## 🏆 Highlights

- Built completely from scratch (no pretrained models)  
- End-to-end ML pipeline  
- Interactive dashboard  
- Clinically meaningful predictions  

---

## 👨‍💻 Team

TheCompilerCrew  
Hackathon Final Submission