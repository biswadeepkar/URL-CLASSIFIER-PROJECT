# Code Documentation – URL Classifier

## Step 1: URL Extraction
```python
with open("url_data.csv", "r", encoding="utf-8") as f:
    text = f.read()
urls = re.findall(r'https?://[^\s"<>()]+', text)
urls = list(set(urls))
df = pd.DataFrame(urls, columns=["url"])
df.to_csv("extracted_urls.csv", index=False)
```
- Reads the raw data file (`url_data.csv`).
- Uses regex to extract `http`/`https` URLs.
- Removes duplicates and saves to `extracted_urls.csv`.



## Step 2: Preprocessing & Labeling
python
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

def auto_label(url):
    url_lower = url.lower()
    if any(k in url_lower for k in ["product", "buy", "item", "detail"]):
        return "product"
    elif any(k in url_lower for k in ["category", "collections", "browse"]):
        return "category"
    return "other"

- Extracts numeric/text features from URLs.
- Labels URLs into `product`, `category`, or `other` based on keywords.



## Step 3: Train-Test Split
```python
X_train, X_test, y_train, y_test = train_test_split(
    urls_df['url'], df['label'],
    test_size=0.2, random_state=42, stratify=df['label']
)
```
- Splits data into training/testing sets.
- Ensures balanced class distribution with `stratify`.



## Step 4: TF-IDF Vectorization + Model Training
```python
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(analyzer='char', ngram_range=(3, 6))),
    ('clf', LogisticRegression(class_weight='balanced', max_iter=2000))
])
pipeline.fit(X_train, y_train)
```
- Uses character-level n-grams for URL pattern detection.
- Trains a Logistic Regression model inside a Scikit-learn pipeline.



## Step 5: Model Evaluation
```python
y_pred = pipeline.predict(X_test)
print(accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
```
- Calculates **accuracy** and prints **classification report**.

---

## Step 6: Save Model
```python
joblib.dump(pipeline, "url_classifier.pkl")
```
- Saves **entire pipeline** (vectorizer + model) for reuse.

---

## Step 7: Bulk Prediction
```python
new_df = pd.read_csv("url_data.csv")
new_df["predicted_label"] = pipeline.predict(new_df["url"])
new_df.to_csv("predicted_urls.csv", index=False)
```
- Loads new raw URL data.
- Predicts labels using the saved pipeline.
- Saves results to `predicted_urls.csv`.
