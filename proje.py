# -*- coding: utf-8 -*-

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import pickle
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import label_binarize
import numpy as np
import seaborn as sns
import pandas as pd

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Parametreler
image_size = 128
batch_size = 32
epochs = 25
dataset_path = 'dataset1'

transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Dataset ve Dataloaders
train_dataset = ImageFolder(root=f"{dataset_path}/train", transform=transform)
valid_dataset = ImageFolder(root=f"{dataset_path}/valid", transform=transform)
test_dataset = ImageFolder(root=f"{dataset_path}/test", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Model
model = models.mobilenet_v2(pretrained=True)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 25)
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

def train_model():
    best_val_loss = float('inf')
    no_improve_epochs = 0
    early_stop_patience = 3
    history = {'train_loss': [], 'val_loss': [], 'train_accuracy': [], 'val_accuracy': []}

    for epoch in range(epochs):
        model.train()
        train_loss, correct_train, total_train = 0, 0, 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            correct_train += (outputs.argmax(1) == labels).sum().item()
            total_train += labels.size(0)

        model.eval()
        val_loss, correct_val, total_val = 0, 0, 0
        with torch.no_grad():
            for inputs, labels in valid_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                correct_val += (outputs.argmax(1) == labels).sum().item()
                total_val += labels.size(0)

        train_acc = 100 * correct_train / total_train
        val_acc = 100 * correct_val / total_val
        history['train_loss'].append(train_loss / len(train_loader))
        history['val_loss'].append(val_loss / len(valid_loader))
        history['train_accuracy'].append(train_acc)
        history['val_accuracy'].append(val_acc)

        print(f"Epoch {epoch+1}: Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve_epochs = 0
            torch.save(model.state_dict(), "bitki_model.pth")
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= early_stop_patience:
                print("Early stopping tetiklendi.")
                break

    # Kaydet
    with open("class_to_idx.pkl", "wb") as f:
        pickle.dump(train_dataset.class_to_idx, f)
    with open("history.pkl", "wb") as f:
        pickle.dump(history, f)

    # Grafikler
    plot_metrics(history)

def plot_metrics(history):
    # Accuracy ve Loss per Epoch
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(history['train_accuracy'], label="Eğitim")
    ax1.plot(history['val_accuracy'], label="Doğrulama")
    ax1.set_title("Epoch'a Göre Doğruluk")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Doğruluk (%)")
    ax1.legend()

    ax2.plot(history['train_loss'], label="Eğitim")
    ax2.plot(history['val_loss'], label="Doğrulama")
    ax2.set_title("Epoch'a Göre Kayıp")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Kayıp")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("accuracy_loss_epoch.png")
    plt.show()

def evaluate_model():
    model.load_state_dict(torch.load("bitki_model.pth"))
    model.eval()

    all_preds, all_labels, all_probs = [], [], []
    class_names = test_dataset.classes
    num_classes = len(class_names)

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names).plot(
        xticks_rotation=90, cmap='Blues')
    plt.title("Karışıklık Matrisi")
    plt.savefig("confusion_matrix.png")
    plt.show()

    # Sınıf bazlı doğruluk
    correct = np.array(all_preds) == np.array(all_labels)
    acc_per_class = {}
    for i, class_name in enumerate(class_names):
        total = np.sum(np.array(all_labels) == i)
        correct_i = np.sum((np.array(all_labels) == i) & correct)
        acc_per_class[class_name] = 100 * correct_i / total

    # Bar Plot
    plt.figure(figsize=(12, 6))
    sns.barplot(x=list(acc_per_class.keys()), y=list(acc_per_class.values()))
    plt.xticks(rotation=90)
    plt.ylabel("Doğruluk (%)")
    plt.title("Sınıf Bazlı Doğruluk")
    plt.tight_layout()
    plt.savefig("class_accuracy_bar.png")
    plt.show()

if __name__ == "__main__":
    train_model()
    evaluate_model()
