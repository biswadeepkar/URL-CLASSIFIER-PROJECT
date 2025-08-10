# Step 1: URL Extraction
import pandas as pd
import re

# Read the raw file as plain text (works for CSV or TXT)
with open("url_data.csv", "r", encoding="utf-8") as f:
    text = f.read()

# Regex to match URLs (http or https)
urls = re.findall(r'https?://[^\s"<>()]+', text)

# Remove duplicates
urls = list(set(urls))

# Save into a DataFrame
df = pd.DataFrame(urls, columns=["url"])

# Save as proper CSV
df.to_csv("extracted_urls.csv", index=False)

print(f"✅ Extracted {len(df)} unique URLs and saved to 'extracted_urls.csv'")


# Step 2: Preprocessing & Feature Engineering
from urllib.parse import urlparse

def extract_features(url):
    parsed = urlparse(url)
    return pd.Series({
        "url_length": len(url),
        "num_digits": sum(c.isdigit() for c in url),
        "num_letters": sum(c.isalpha() for c in url),
        "num_special_chars": len(re.findall(r'[^a-zA-Z0-9]', url)),
        "has_https": int(parsed.scheme == "https"),
        "num_subdirs": url.count('/'),
        "domain_length": len(parsed.netloc)
    })

df = pd.read_csv("extracted_urls.csv")
features = df["url"].apply(extract_features)


# Step 3: Auto Labeling for Product/Category/Other
def auto_label(url):
    u = url.lower()

    # Product page detection
    if any(k in u for k in ["/dp/", "/product/", "/buy", "/checkout", "/order", "/add-to-cart"]):
        return "product"

    # Category page detection
    if any(k in u for k in ["/category", "/search", "/collections", "/list", "/shop", "/s?"]):
        return "category"

    # Everything else
    return "other"

df["label"] = df["url"].apply(auto_label)

# Merge features + labels (features not used directly in TF-IDF model but saved for reference)
final_df = pd.concat([features, df["label"]], axis=1)

# Save preprocessed + labeled dataset
final_df.to_csv("processed_url_data.csv", index=False)
print("✅ Preprocessed data with product/category/other labels saved to 'processed_url_data.csv'")


# Step 4: Train/Test Split
from sklearn.model_selection import train_test_split

X = df["url"]
y = df["label"]

# Stratified split to balance classes
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("✅ Train/Test split completed.")
print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")


# Step 5: Build Pipeline (Vectorization + Model)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

model_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 6))),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=2000))
])

print("✅ TF-IDF vectorization + Logistic Regression pipeline ready.")


# Step 6: Train Model
model_pipeline.fit(X_train, y_train)
print("✅ Model training completed.")


# Step 7: Model Evaluation
from sklearn.metrics import classification_report, accuracy_score

y_pred = model_pipeline.predict(X_test)
acc = accuracy_score(y_test, y_pred) * 100

print("\n📊 Model Performance:")
print(f"Accuracy: {acc:.2f} %\n")
print("Classification Report:\n", classification_report(y_test, y_pred))


# Step 8: Save Model & Vectorizer Together
import joblib
joblib.dump(model_pipeline, "url_classifier.pkl")
print("✅ Model and vectorizer saved together as 'url_classifier.pkl'")


# Step 9: Bulk Prediction

import pandas as pd
import re
import joblib
from urllib.parse import urlparse


input_file = "url_data.csv"      # Raw file from company
output_file = "predicted_urls.csv"
model_file = "url_classifier.pkl"  # Saved pipeline (vectorizer + model)
#

#  Read raw  file
with open(input_file, "r", encoding="utf-8") as f:
    text = f.read()

#  Extract URLs with regex
urls = re.findall(r'https?://[^\s"<>()]+', text)
urls = list(set(urls))  # Remove duplicates

df = pd.DataFrame(urls, columns=["url"])

#  Load saved pipeline (vectorizer + model in one)
pipeline = joblib.load(model_file)

# ️Predict labels
df["predicted_label"] = pipeline.predict(df["url"])

#  Save results
df.to_csv(output_file, index=False)
print(f"✅ Predictions saved to '{output_file}'")
