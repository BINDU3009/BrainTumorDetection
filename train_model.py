
import os
import cv2
import joblib
import json
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

DATASET_PATH = "dataset"

CATEGORIES = {
    "no_tumor": 0,
    "tumor": 1
}


# ---------- FEATURE EXTRACTION ----------
def extract_features(image_path):

    image = cv2.imread(image_path)

    if image is None:
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64))

    normalized = resized.astype(np.float32) / 255.0

    mean = np.mean(normalized)
    std = np.std(normalized)
    minimum = np.min(normalized)
    maximum = np.max(normalized)

    histogram = cv2.calcHist(
        [resized], [0], None, [32], [0, 256]
    ).flatten()

    histogram = histogram / (histogram.sum() + 1e-7)

    features = np.concatenate([
        normalized.flatten(),
        histogram,
        np.array([mean, std, minimum, maximum])
    ])

    return features


# ---------- LOAD DATASET ----------
X = []
y = []

print("Loading MRI dataset...")

for category, label in CATEGORIES.items():

    folder = os.path.join(DATASET_PATH, category)

    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Folder not found: {folder}")

    for root, dirs, files in os.walk(folder):

        for filename in files:

            if filename.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp")
            ):

                path = os.path.join(root, filename)
                features = extract_features(path)

                if features is not None:
                    X.append(features)
                    y.append(label)

X = np.array(X)
y = np.array(y)

print("\nDataset Information")
print("-------------------------")
print("Total Images:", len(X))
print("No Tumor Images:", np.sum(y == 0))
print("Tumor Images:", np.sum(y == 1))

if len(X) == 0:
    raise ValueError("No valid MRI images found.")

if np.sum(y == 0) < 5 or np.sum(y == 1) < 5:
    raise ValueError("At least 5 images per category are required.")


# ---------- TRAIN TEST SPLIT ----------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Images:", len(X_train))
print("Testing Images:", len(X_test))


# ---------- SVM MODEL ----------
model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        class_weight="balanced"
    ))
])

print("\nTraining SVM Model...")

model.fit(X_train, y_train)


# ---------- PREDICTION ----------
predictions = model.predict(X_test)


# ---------- MODEL EVALUATION ----------
accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions, zero_division=0
)

recall = recall_score(
    y_test, predictions, zero_division=0
)

f1 = f1_score(
    y_test, predictions, zero_division=0
)

matrix = confusion_matrix(
    y_test, predictions, labels=[0, 1]
)

report = classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["No Tumor", "Tumor"],
    zero_division=0,
    output_dict=True
)

print("\nMODEL EVALUATION")
print("-------------------------")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall:", round(recall * 100, 2), "%")
print("F1 Score:", round(f1 * 100, 2), "%")

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["No Tumor", "Tumor"],
        zero_division=0
    )
)

print("\nCONFUSION MATRIX")
print(matrix)


# ---------- SAVE MODEL AND RESULTS ----------
os.makedirs("model", exist_ok=True)

joblib.dump(
    model,
    "model/brain_tumor_svm.joblib"
)

evaluation_results = {
    "total_images": int(len(X)),
    "training_images": int(len(X_train)),
    "testing_images": int(len(X_test)),
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "confusion_matrix": matrix.tolist(),
    "classification_report": report
}

with open(
    "model/evaluation_results.json",
    "w"
) as file:
    json.dump(evaluation_results, file, indent=4)

print("\nModel saved successfully!")
print("Evaluation results saved successfully!")
