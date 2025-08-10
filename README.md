. URL Classifier Project

 📌 Overview
This project is designed to **classify URLs** into three categories:
- product
- category
- other

It uses **Machine Learning (Logistic Regression with TF-IDF vectorization)** to analyze URL patterns and predict the category of unseen URLs.

The project processes raw data (URLs), extracts features, trains a classification model, and provides predictions for new URLs.

---

## 🚀 Features
- Automatic URL Extraction** from raw text or CSV.
- Data Preprocessing & Feature Engineering** for URL classification.
- Label Generation** based on keyword rules.
- Model Training & Evaluation** using TF-IDF + Logistic Regression.
- Prediction Pipeline** for bulk classification of new URLs.
- Model Saving** (`url_classifier.pkl`) for reuse without retraining.

---

## 🛠 Requirements
Install dependencies:
```bash
pip install pandas scikit-learn joblib
```

---

## 📂 Project Structure
```
URL_CLASSIFIER_PROJECT/
├── main.py                    # Main script
├── url_data.csv               # Raw data file from company
├── extracted_urls.csv         # URLs extracted from raw data
├── processed_url_data.csv     # Preprocessed + labeled data
├── url_classifier.pkl         # Saved ML model
├── predicted_urls.csv         # Predictions for new URLs
├── README.md                  # Project overview
└── CODE_DOCUMENTATION.md      # Detailed code explanation
```



# 🖥️ How to Run
1. Place your raw data file as `url_data.csv` in the project folder.
2. Run:
```bash
python main.py
```
3. The script will:
   - Extract unique URLs
   - Preprocess & label them
   - Train and evaluate the model
   - Save predictions for new data (if provided)
4. Check `predicted_urls.csv` for output predictions.



# 📊 Model Performance
Example from training:
```
Accuracy: 100.00 %

Classification Report:
               precision    recall  f1-score   support

    category       1.00      1.00      1.00
       other       1.00      1.00      1.00
     product       1.00      1.00      1.00
```



 📌 Author
Developed by [Biswadeep Kar]** for **[Vooraf Technology Private Limited]**, 2025.
