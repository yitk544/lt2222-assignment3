import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from topicmodel import TopicModel
import matplotlib.pyplot as plt

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dev_embeddings")
    parser.add_argument("--dev_labels")
    args = parser.parse_args()

    X = np.load(args.embeddings)
    y_raw = np.load(args.labels, allow_pickle=True)

    classes = sorted(list(set(y_raw)))
    label_to_id = {}
    for i, label in enumerate(classes):
        label_to_id[label] = i
    y = np.array([label_to_id[label] for label in y_raw])

    np.save("classes.npy", classes)

    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)

    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    input_dim = X.shape[1]
    num_classes = len(classes)

    model = TopicModel(input_dim, num_classes)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    criterion = nn.CrossEntropyLoss()

    use_dev = args.dev_embeddings is not None and args.dev_labels is not None
    if use_dev:
        X_dev = np.load(args.dev_embeddings)
        y_dev_raw = np.load(args.dev_labels, allow_pickle=True)
        y_dev = np.array([label_to_id[label] for label in y_dev_raw])
        X_dev_tensor = torch.tensor(X_dev, dtype=torch.float32)
        y_dev_tensor = torch.tensor(y_dev, dtype=torch.long)

    dev_accuracies = []

    for epoch in range(args.epochs):
        total_loss = 0
        for batch_x, batch_y in dataloader:
            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print("epoch", epoch + 1, "loss:", total_loss / len(dataloader))

        if use_dev:
            with torch.no_grad():
                dev_output = model(X_dev_tensor)
                dev_pred = torch.argmax(dev_output, dim=1)
                correct = (dev_pred == y_dev_tensor).sum().item()
                acc = correct / len(y_dev_tensor)
                dev_accuracies.append(acc)
                print("dev accuracy:", acc)

    torch.save(model, args.output)
    print("saved model to", args.output)

    if use_dev:
        plt.plot(range(1, args.epochs + 1), dev_accuracies)
        plt.xlabel("epoch")
        plt.ylabel("accuracy")
        plt.title("dev accuracy over epochs")
        plt.savefig("training_plot.png")
        print("saved plot to training_plot.png")