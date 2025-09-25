from sklearn.ensemble import RandomForestClassifier 
from matplotlib import pyplot as plt
import numpy as np 
import pandas as pd 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import accuracy_score 
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import recall_score , precision_recall_curve , f1_score , precision_score

# Load data
email_df  = pd.read_csv("C:/archive (2)/emails.csv")

# Preprocess text - remove "Subject:" and strip whitespace
email_df["cleaned_text"] = email_df["text"].str.replace("Subject:" , "" , case= False)
email_df["cleaned_text"] = email_df["cleaned_text"].str.strip()
print(email_df.head())

# Prepare features and target
email_text = email_df["cleaned_text"]
spam_labels = email_df["spam"]

# Convert text to numerical features
text_vectorizer = CountVectorizer()
X_vectorized = text_vectorizer.fit_transform(email_text)  

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X_vectorized, spam_labels, test_size=0.2, random_state=42, stratify=spam_labels)

# Train Random Forest model
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Get predictions and probabilities
y_pred = rf_model.predict(X_test)
y_proba = rf_model.predict_proba(X_test)[:,1]

# Apply threshold to classify emails
classification_threshold = 0.36
y_pred_adjusted = (y_proba >= classification_threshold).astype(int)

# Test on new email examples
spam_email = [" You won a free iPhone. Click here to claim it."]
spam_email_vectorized = text_vectorizer.transform(spam_email)
spam_prediction_proba = rf_model.predict_proba(spam_email_vectorized)[:,1]
spam_prediction = (spam_prediction_proba >= classification_threshold).astype(int)
print("Spam email prediction:", spam_prediction)  

normal_email = ["Hey Ahmed, can we meet tomorrow at 3 PM to discuss the project update?"]
normal_email_vectorized = text_vectorizer.transform(normal_email) 
normal_prediction_proba = rf_model.predict_proba(normal_email_vectorized)[:,1]
normal_prediction = (normal_prediction_proba >= classification_threshold).astype(int)
print("Normal email prediction:", normal_prediction)

# Calculate performance metrics
recall_score = recall_score(y_test, y_pred_adjusted)
print("Recall (Sensitivity):", recall_score)

f1_score_value = f1_score(y_test, y_pred_adjusted)
print("F1 Score:", f1_score_value)

precision_score_value = precision_score(y_test, y_pred_adjusted)
print("Precision Score:", precision_score_value)

# Find optimal threshold using precision-recall curve
precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)

# Calculate F1 scores and avoid last value (no corresponding threshold)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-6)
f1_scores = f1_scores[:-1]  # Remove last value to match thresholds length

# Find best threshold based on maximum F1 score
best_index = np.argmax(f1_scores) 
optimal_threshold = thresholds[best_index]
print("Optimal threshold from PR curve:", optimal_threshold)

# Plot F1 score vs threshold
plt.plot(thresholds, f1_scores)
plt.xlabel("Threshold")
plt.ylabel("F1 Score")
plt.title("F1 Score vs Threshold")
plt.show()