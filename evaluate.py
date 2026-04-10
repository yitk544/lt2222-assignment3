import argparse
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--classes", default="classes.npy")
    args = parser.parse_args()

    model = torch.load(args.model, weights_only=False)
    model.eval()

    X = np.load(args.embeddings)
    y_raw = np.load(args.labels, allow_pickle=True)
    classes = np.load(args.classes, allow_pickle=True)

    label_to_id = {}
    for i, label in enumerate(classes):
        label_to_id[label] = i
    y_true = np.array([label_to_id[label] for label in y_raw])

    X_tensor = torch.tensor(X, dtype=torch.float32)

    with torch.no_grad():
        output = model(X_tensor)
        y_pred = torch.argmax(output, dim=1).numpy()

    acc = accuracy_score(y_true, y_pred)
    print("accuracy:", acc)
    print("chance level:", 1 / len(classes))

    cm = confusion_matrix(y_true, y_pred)
    print("classes:", list(classes))
    print("confusion matrix:")
    print(cm)