import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("fake_job_postings_dataset.csv.csv")

# Remove missing values
data = data.dropna(subset=["description", "fraudulent"])

# Input and output
X = data["description"]
y = data["fraudulent"]

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert text into numbers
tfidf = TfidfVectorizer(max_features=5000)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Create machine learning model
model = LogisticRegression(max_iter=1000)

# Train model
model.fit(X_train_tfidf, y_train)

# Test model
prediction = model.predict(X_test_tfidf)

# Calculate accuracy
accuracy = accuracy_score(y_test, prediction)

print("Model trained successfully!")
print("Accuracy:", accuracy)


# Test a new job
job = input("\nEnter a job description: ")

# Convert the job description into TF-IDF
job_tfidf = tfidf.transform([job])

# Predict
result = model.predict(job_tfidf)

if result[0] == 1:
    print("🚨 FAKE JOB")
else:
    print("✅ REAL JOB")