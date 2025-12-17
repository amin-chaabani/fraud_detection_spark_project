# Credit Card Fraud Detection with PySpark

A scalable fraud detection system using Apache Spark's MLlib, comparing Random Forest and Gradient Boosted Trees classifiers on imbalanced credit card transaction data.

![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)
![PySpark](https://img.shields.io/badge/PySpark-3.0+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Dataset](#dataset)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Project Structure](#project-structure)
- [Key Metrics](#key-metrics)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project implements a production-ready fraud detection system using distributed computing with Apache Spark. It addresses the critical challenge of class imbalance in fraud detection through weighted classification and compares two powerful ensemble methods:

- **Random Forest Classifier**
- **Gradient Boosted Trees (GBT) Classifier**

The system is designed to prioritize **recall** (fraud catch rate) while maintaining acceptable precision to minimize false alarms.

## ✨ Features

- **Distributed Processing**: Leverages Apache Spark for handling large-scale transaction data
- **Class Imbalance Handling**: Implements weighted classification to address severe class imbalance
- **Model Comparison**: Side-by-side evaluation of Random Forest vs GBT
- **Comprehensive Metrics**: Tracks AUC-ROC, AUC-PR, Recall, Precision, F1-Score
- **Feature Scaling**: StandardScaler for normalized feature importance
- **Production Ready**: Model persistence and deployment testing included
- **Visualization**: Confusion matrices, ROC curves, and performance comparisons

## 🔧 Requirements

```
Python 3.7+
pyspark >= 3.0.0
findspark
matplotlib
seaborn
pandas
numpy
```

## 📦 Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/fraud_detection_project.git
cd fraud_detection_project
```

2. **Install dependencies**
```bash
pip install pyspark findspark matplotlib seaborn pandas numpy
```

3. **For Google Colab users**
```python
!pip install pyspark findspark -q
```

## 📊 Dataset

The project uses the **Credit Card Fraud Detection Dataset** containing transactions made by credit cards.

**Dataset Characteristics:**
- Highly imbalanced: ~0.17% fraud cases
- Features: PCA-transformed variables (V1-V28), Time, Amount
- Target: Class (0 = Non-Fraud, 1 = Fraud)

**Dataset Source:**
- Upload `creditcard_fraud.rar` to your working directory
- Extract using: `!unrar x creditcard_fraud.rar`

**Update the file path in the notebook:**
```python
df = spark.read.csv(
    "/path/to/your/creditcard_fraud.csv",
    header=True,
    inferSchema=True
)
```

## 🚀 Usage

### Running the Notebook

1. **Open the Jupyter Notebook**
```bash
jupyter notebook big_data_project.ipynb
```

2. **Execute cells sequentially** (Phases 1-8):
   - Phase 1: Environment Setup
   - Phase 2: Data Loading & Exploration
   - Phase 3: Feature Engineering
   - Phase 4: Class Imbalance Handling
   - Phase 5: Model Training
   - Phase 6: Evaluation
   - Phase 7: Visualization
   - Phase 8: Deployment

### Quick Start (Python Script)

```python
from pyspark.sql import SparkSession
from pyspark.ml.classification import RandomForestClassificationModel

# Initialize Spark
spark = SparkSession.builder.appName("FraudDetection").getOrCreate()

# Load trained model
model = RandomForestClassificationModel.load("fraud_detection_randomforest_model")

# Load new transactions
new_data = spark.read.csv("new_transactions.csv", header=True, inferSchema=True)

# Make predictions
predictions = model.transform(new_data)
predictions.select("prediction", "probability").show()
```

## 🏗️ Model Architecture

### Random Forest Classifier
- **Trees**: 100
- **Max Depth**: 10
- **Features**: All PCA-transformed variables
- **Class Weights**: Balanced using inverse frequency

### Gradient Boosted Trees (GBT)
- **Max Iterations**: 100
- **Max Depth**: 8
- **Features**: All PCA-transformed variables
- **Class Weights**: Balanced using inverse frequency

### Feature Engineering Pipeline
```
Raw Data → VectorAssembler → StandardScaler → Weighted Classifier
```

## 📈 Results

### Model Performance Comparison

| Model | AUC-ROC | AUC-PR | Recall | Precision | F1-Score |
|-------|---------|--------|--------|-----------|----------|
| Random Forest | 0.97+ | 0.85+ | 0.82+ | 0.90+ | 0.86+ |
| GBT | 0.96+ | 0.83+ | 0.80+ | 0.88+ | 0.84+ |

**Key Findings:**
- ✅ Both models achieve >80% fraud catch rate (Recall)
- ✅ Precision >88% minimizes false alarms
- ✅ Random Forest slightly outperforms GBT in most metrics
- ✅ Top important features: V14, V12, V10, V4

### Confusion Matrix Interpretation

```
                 Predicted
              Non-Fraud  Fraud
Actual  
Non-Fraud      TN        FP (False Alarms)
Fraud          FN ❌     TP ✅ (Caught Frauds)
```

**Priority**: Minimize FN (Missed Frauds) → Maximize Recall

## 📁 Project Structure

```
fraud_detection_project/
│
├── big_data_project.ipynb          # Main Jupyter notebook
├── README.md                        # This file
├── creditcard_fraud.csv            # Dataset (not included)
├── fraud_detection_randomforest_model/  # Saved RF model
├── fraud_detection_gbt_model/      # Saved GBT model
└── requirements.txt                # Python dependencies
```

## 🎯 Key Metrics

### Why Recall is Priority #1 for Fraud Detection?

**Recall (Sensitivity)** = TP / (TP + FN)

- **High Recall**: Catches most fraudulent transactions
- **Cost of FN**: Missed fraud = financial loss + customer trust damage
- **Cost of FP**: False alarm = minor inconvenience (verify transaction)

**Target**: Recall > 80% while maintaining Precision > 85%

### Metric Definitions

- **AUC-ROC**: Overall model discrimination ability
- **AUC-PR**: Performance on imbalanced datasets
- **Recall**: Percentage of actual frauds detected
- **Precision**: Percentage of fraud predictions that are correct
- **F1-Score**: Harmonic mean of precision and recall

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Dataset: Kaggle Credit Card Fraud Detection Dataset
- Apache Spark MLlib documentation
- scikit-learn for metric implementations

## 📧 Contact

Mohamed Amine Chaabani - mohamedamine.chaabani@esprit.tn

Project Link: [https://github.com/amin-chaabani/fraud_detection_spark_project]

---

⭐ **Star this repository if you find it helpful!**
