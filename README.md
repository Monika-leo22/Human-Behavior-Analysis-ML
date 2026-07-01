# 🧠 Human Behavior Analysis Using Machine Learning

An ML-powered system that analyzes and predicts human behavioral
patterns using synthetically generated data with Faker library.

---

## 📌 Business Problem
Companies struggle to understand what influences customer
purchasing decisions and engagement patterns from large
behavioral datasets.

---

## 🎯 Business Questions Answered
- Which factors influence customer behavior?
- How do demographics affect purchasing decisions?
- Can customer behavior be predicted accurately?
- Which customers show Positive, Negative, or Neutral behavior?

---

## ✨ Features
- 🔄 Generates 1000 synthetic customer records using Faker
- 🧹 Cleans and preprocesses behavioral data
- 🏷️ Classifies behavior as Positive, Negative, or Neutral
- 🌲 Trains Random Forest classifier
- 📊 Visualizes behavior distribution and feature importance
- 🎯 Fixed random seed for consistent results every run

---

## 📊 Model Performance

| Metric | Negative | Neutral | Positive | Overall |
|---|---|---|---|---|
| Precision | 1.00 | 1.00 | 1.00 | 1.00 |
| Recall | 1.00 | 1.00 | 1.00 | 1.00 |
| F1-Score | 1.00 | 1.00 | 1.00 | 1.00 |
| Support | 18 | 244 | 38 | 300 |
| **Accuracy** | | | | **100%** |

---

## 📈 Predicted Behavior Summary

| Behavior | Count |
|---|---|
| Neutral | 244 |
| Positive | 38 |
| Negative | 18 |
| **Total** | **300** |

---

## 🔍 Feature Importance

| Feature | Importance |
|---|---|
| Activity_Type | 0.63 |
| Duration | 0.31 |
| Location | 0.05 |
| Device_Type | 0.01 |

---

## 🛠 Tools & Technologies

| Category | Tools |
|---|---|
| Language | Python |
| Data Generation | Faker |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, Random Forest |
| Visualization | Matplotlib |
| IDE | VS Code / Anaconda |

---

## 📁 Project Structure

```
Human-Behavior-Analysis-ML/
├── human_behavior_analysis.py
├── synthetic_user_activity.csv
├── README.md
└── screenshots/
    ├── Behavior Distribution Chart.png
    ├── Accuracy & Classification Report.png
    ├── Feature Importance Chart.png
    └── Final Summary & Predictions.png
```

---

## ⚙️ Installation & Setup

### Step 1: Clone Repository
```bash
git clone https://github.com/Monika-leo22/Human-Behavior-Analysis-ML.git
cd Human-Behavior-Analysis-ML
```

### Step 2: Install Libraries
```bash
pip install pandas numpy faker scikit-learn matplotlib
```

### Step 3: Run the Code
```bash
python human_behavior_analysis.py
```

---

## 🖼️ Screenshots

### Behavior Distribution
![Behavior](screenshots/Behavior%20Distribution%20Chart.png)

### Accuracy & Classification Report
![Accuracy](screenshots/Accuracy%20%26%20Classification%20Report.png)

### Feature Importance
![Features](screenshots/Feature%20Importance%20Chart.png)

### Final Summary
![Summary](screenshots/Final%20Summary%20%26%20Predictions.png)

---

## 👩‍💻 Author
**Mounika Gudapati**
- 🔗 GitHub: [github.com/Monika-leo22](https://github.com/Monika-leo22)
- 🔗 LinkedIn: [linkedin.com/in/mounika-gudapati-89423a326](https://linkedin.com/in/mounika-gudapati-89423a326)
- 📧 Email: gudapatimounika7@gmail.com

---
⭐ If you found this useful, please give it a star on GitHub!