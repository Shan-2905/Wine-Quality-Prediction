# 🍷 Wine Quality Prediction using Machine Learning

## 📌 Project Overview

This project predicts the quality of red wine using Machine Learning classification algorithms. The dataset contains various physicochemical properties of wine, and the model learns to classify wine quality based on these features.

The project includes data preprocessing, exploratory data analysis (EDA), visualization, model training, evaluation, and comparison of multiple machine learning algorithms.

---

## 📂 Project Structure

```
Wine-Quality-Prediction/
│
├── dataset/
│   └── WineQT.csv
│
├── images/
│   ├── quality_distribution.png
│   ├── correlation_heatmap.png
│   ├── alcohol_vs_quality.png
│   └── model_comparison.png
│
├── main.py
├── requirements.txt
└── README.md
```

---

## 🚀 Features

- Load and inspect dataset
- Check missing values
- Check duplicate records
- Display descriptive statistics
- Exploratory Data Analysis (EDA)
- Data visualization using Matplotlib & Seaborn
- Train multiple Machine Learning models
- Compare model performance
- Identify the best-performing model

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

## 📊 Dataset Information

- Dataset: WineQT.csv
- Records: **1,143**
- Features: **13**
- Missing Values: **0**
- Duplicate Records: **0**

---

## 🤖 Machine Learning Models

The following models were implemented:

- Random Forest Classifier
- Support Vector Classifier (SVC)
- SGD Classifier

---

## 📈 Model Performance

| Model | Accuracy |
|----------|-----------|
| Random Forest | **91.70%** |
| SVC | **88.21%** |
| SGD Classifier | **88.65%** |

### 🏆 Best Model

**Random Forest Classifier**

Accuracy: **91.70%**

---

## 📷 Visualizations

The project generates several visualizations, including:

- Wine Quality Distribution
- Correlation Heatmap
- Alcohol vs Quality
- Model Accuracy Comparison

All generated charts are saved in the **images/** folder.

---

## ▶️ How to Run

### Clone Repository

```bash
git clone https://github.com/yourusername/Wine-Quality-Prediction.git
```

### Navigate

```bash
cd Wine-Quality-Prediction
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run

```bash
python main.py
```

---

## ✅ Output

The program performs:

- Data loading
- Data inspection
- Data cleaning
- Exploratory Data Analysis
- Visualization
- Model training
- Model evaluation
- Accuracy comparison
- Best model selection

---

## 📌 Author

**Santhosh D**

Aspiring Data Analyst | Python | SQL | Power BI | Machine Learning