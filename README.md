# Student-Performance-Prediction-Using-Gaussian-Naive-Bayes

A machine learning project that predicts whether a student will **Pass** or **Fail** based on Attendance, Study Hours, and Previous Marks — with a full Streamlit web interface built into a single Jupyter Notebook.

---

## 📌 Project Overview

Educational institutions often struggle to identify at-risk students before it's too late. This project solves that problem by using the **Gaussian Naive Bayes** algorithm to analyze historical student data and predict academic outcomes with high accuracy. The model learns statistical patterns from past records and instantly predicts whether a new student is likely to Pass or Fail.

---

## 🎯 Features

- ✅ Predicts **Pass / Fail** outcome for any student
- 📊 Full **Exploratory Data Analysis** with 6 visualizations
- 🤖 **Gaussian Naive Bayes** classifier (best for numerical data)
- 📈 **Confusion Matrix** + **5-Fold Cross Validation**
- 🔮 Live predictions with **confidence scores & probabilities**
- 🚀 Interactive **Streamlit Frontend** launched directly from the notebook
- 📐 Mathematical explanation of how Naive Bayes works

---

## 🧠 Algorithm — Gaussian Naive Bayes

Naive Bayes uses **Bayes' Theorem** to calculate the probability of each class:
P(Class | Features) = P(Features | Class) × P(Class) / P(Features)

The class with the **highest probability** wins the prediction.

---

## 📂 Project Structure
All code lives in one `.ipynb` file:

| Cell | Description |
|------|-------------|
| 1 | Install & Import Libraries |
| 2 | Dataset Creation (30 students) |
| 3 | Exploratory Data Analysis (6 plots) |
| 4 | Train Gaussian Naive Bayes Model |
| 5 | Confusion Matrix & CV Scores |
| 6 | Predict New Students |
| 7 | Mathematical Explanation |
| 8 | Write & Launch Streamlit App |

---

## 📊 Dataset

| Attendance | Study Hours | Previous Marks | Result |
|------------|-------------|----------------|--------|
| 95% | 4 hrs | 88 | Pass |
| 90% | 3 hrs | 75 | Pass |
| 70% | 1 hr | 45 | Fail |
| 55% | 1 hr | 35 | Fail |
| ... | ... | ... | ... |

- **30 student records** total
- **3 input features** → 1 output label (Pass / Fail)

---

## 🚀 How to Run

### ▶️ Option 1 — Local Jupyter

```bash
# 1. Clone or download the notebook
# 2. Install dependencies
pip install streamlit scikit-learn pandas numpy matplotlib seaborn jupyter

# 3. Open the notebook
jupyter notebook Student_Performance_Prediction.ipynb

# 4. Run all cells (Cell → Run All)
# 5. Open browser at:
#    http://localhost:8501
```

### ▶️ Option 2 — Google Colab
Upload Student_Performance_Prediction.ipynb to Colab
Run all cells
After Cell 8 finishes, run these two extra cells:
```bash
!npm install -g localtunnel
```

```bash
!lt --port 8501
```
---

## 🖥️ Streamlit App Features

| Tab | What It Shows |
|-----|---------------|
| 🔮 Predict | Sliders for input → instant Pass/Fail prediction + confidence |
| 📊 Data | Dataset table, class distribution pie chart, feature histograms |
| 📈 Model | Confusion matrix, CV bar chart, classification report |
| 📐 Theory | Bayes theorem, learned parameters, project workflow |

---

## 🎯 Model Performance

| Metric | Score |
|--------|-------|
| Test Accuracy | **87.5%** |
| CV Accuracy (5-Fold) | **96.7%** |
| Algorithm | Gaussian Naive Bayes |
| Train / Test Split | 75% / 25% |

---

## 💡 Example Predictions

| Attendance | Study Hours | Previous Marks | Prediction |
|------------|-------------|----------------|------------|
| 90% | 3 hrs | 78 | ✅ **Pass** |
| 55% | 1 hr | 38 | ❌ **Fail** |
| 75% | 2 hrs | 60 | ✅ **Pass** |
| 40% | 1 hr | 25 | ❌ **Fail** |

---

## 🛠️ Technologies Used

| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| Scikit-Learn | Naive Bayes, metrics, preprocessing |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Matplotlib | Plotting & visualization |
| Seaborn | Heatmaps & styled charts |
| Streamlit | Interactive web frontend |
| Jupyter Notebook | Development & delivery |

---

## 🌍 Real-World Applications

- 🏫 Early identification of at-risk students
- 📋 Academic performance monitoring systems
- 🎯 Personalized learning recommendations
- 🏛️ School and college management platforms
- 📊 Educational analytics dashboards

---

## 📐 Key Thresholds (Rule of Thumb)

| Feature | Good | Needs Improvement |
|---------|------|-------------------|
| Attendance | ≥ 75% | < 75% |
| Study Hours | ≥ 2 hrs/day | < 2 hrs/day |
| Previous Marks | ≥ 60 | < 60 |

---

## 👨‍💻 Author
SAMEEKSHA 
Built with ❤️ using Python, Scikit-Learn & Streamlit.

---

## 📄 License

This project is open source and free to use for educational purposes.

