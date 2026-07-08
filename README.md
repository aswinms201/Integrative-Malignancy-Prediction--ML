# 🔬 Cancer Cell Classification using Machine Learning

An end-to-end Machine Learning project that classifies cell samples as **Benign** or **Malignant** based on cytological and genomic features. The project includes data preprocessing, training a Random Forest Classifier model, and a web interface built using Streamlit.

---

## 🚀 Features

* **Complete ML Pipeline:** Handles exploratory data analysis, data transformation, model training, and performance evaluation.
* **Dual-Category Preprocessing:** Uses `make_column_transformer` and `OneHotEncoder` to safely handle categorical clinical features like DNA Ploidy status.
* **Interactive UI:** A multi-column Streamlit web dashboard allowing users to input 26 distinct cellular metrics and receive real-time predictions with confidence percentages.

---

## 🛠️ Tech Stack

* **Language:** Python
* **Machine Learning Library:** Scikit-Learn
* **Data Processing & Viz:** Pandas, NumPy, Matplotlib
* **Model Serialization:** Pickle
* **Web Framework:** Streamlit

---

## 📂 Project Structure

```text
├── main.py                     # Combined training script & Streamlit application
├── column_transformer.pkl      # Saved Scikit-Learn column transformer for preprocessing
├── cancer_model.pkl            # Trained Random Forest model binary
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
