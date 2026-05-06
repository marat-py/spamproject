import re
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# -------------------------
# TEXT CLEANING FUNCTION
# -------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# -------------------------
# LOAD DATASET
# -------------------------
df = pd.read_csv("spam.csv", encoding="latin-1")

# Keep only useful columns
df = df.iloc[:, :2]
df.columns = ["label", "message"]

# Clean messages
df["clean_message"] = df["message"].apply(clean_text)

# Convert labels to numbers
df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

# Show class distribution
print("\n--- Dataset Class Distribution ---\n")
print(df["label"].value_counts())
print("\nClass Percentages:\n")
print((df["label"].value_counts(normalize=True) * 100).round(2).astype(str) + "%")


# -------------------------
# FEATURES AND LABELS
# -------------------------
X = df["clean_message"]
y = df["label_num"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert text into numerical features
vectorizer = TfidfVectorizer(stop_words="english")
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Predictions
y_pred = model.predict(X_test_tfidf)

# Training predictions for overfitting check
train_pred = model.predict(X_train_tfidf)

# Accuracy
train_acc = accuracy_score(y_train, train_pred)
test_acc = accuracy_score(y_test, y_pred)

print("\n--- Model Performance ---\n")
print(f"Training Accuracy: {train_acc:.4f}")
print(f"Testing Accuracy:  {test_acc:.4f}")

if abs(train_acc - test_acc) < 0.05:
    print("Overfitting Check: No major overfitting detected.")
else:
    print("Overfitting Check: Possible overfitting detected.")

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))


# -------------------------
# SAVE MODEL
# -------------------------
with open("spam_model.pkl", "wb") as f:
    pickle.dump((model, vectorizer), f)

print("Saved trained model as spam_model.pkl")


# -------------------------
# HELPER FUNCTION
# -------------------------
feature_names = vectorizer.get_feature_names_out()


def predict_message(message):
    cleaned = clean_text(message)
    user_vec = vectorizer.transform([cleaned])
    pred = model.predict(user_vec)[0]
    probs = model.predict_proba(user_vec)[0]
    confidence = max(probs)

    label = "Spam" if pred == 1 else "Ham"

    print(f"Message: {message}")
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2f}")

    # Show important words only for spam predictions
    if pred == 1:
        indices = user_vec.nonzero()[1]
        words = [feature_names[i] for i in indices]

        if words:
            print("Important words:", ", ".join(words[:10]))

    print()


# -------------------------
# AUTO DEMO MESSAGES
# -------------------------
print("\n--- Demo Messages ---\n")

demo_messages = [
    "WINNER!! You have been selected for a FREE vacation. Call now!!!",
    "URGENT: Your account has been compromised. Verify immediately",
    "Hey, we tried to contact you about your reward. Please reply ASAP",
    "Hey are you coming to class today?",
    "Don't forget to submit the assignment before midnightgi",
    "Can you grab food on your way back?",
    "free prize claim NOW NOW NOW!!!",
    "my account was hacked i will talk to you through email",
    "yo bro i swear if you don't hop on game i will jump you"
]

for msg in demo_messages:
    predict_message(msg)


# -------------------------
# INTERACTIVE TESTING
# -------------------------
print("\n--- Try Your Own Message ---\n")

while True:
    user_msg = input("Type a message to classify (or type 'exit'): ")

    if user_msg.lower() == "exit":
        print("EXITING DEMO")
        break

    predict_message(user_msg)