# Snap Code: BiomedCLIP Brain Tumor Classification Training

import os, torch, time, numpy as np
from torch import nn, optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms, datasets
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# -------------------------
# Dataset Setup
# -------------------------
data_dir = "Dataset"
train_transform = transforms.Compose([
    transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(),
    transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
val_transform = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
train_dataset = datasets.ImageFolder(root=data_dir, transform=train_transform)
val_dataset = datasets.ImageFolder(root=data_dir, transform=val_transform)
class_to_idx = train_dataset.class_to_idx

# -------------------------
# Weighted Sampling for Imbalance
# -------------------------
class_counts = [0]*len(class_to_idx)
for _, label in train_dataset.samples: class_counts[label] += 1
total_samples = sum(class_counts)
class_weights = [total_samples/(len(class_counts)*c) for c in class_counts]
sample_weights = [class_weights[label] for _, label in train_dataset.samples]
sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

# -------------------------
# Data Loaders
# -------------------------
train_loader = DataLoader(train_dataset, batch_size=16, sampler=sampler)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# -------------------------
# Model Setup
# -------------------------
from transformers import AutoModelForImageClassification
model = AutoModelForImageClassification.from_pretrained("Main Model/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
model.classifier = nn.Linear(model.classifier.in_features, len(class_to_idx))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, device=device))
optimizer = optim.Adam(model.parameters(), lr=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

# -------------------------
# Training Loop
# -------------------------
epochs = 10
best_f1 = 0
for epoch in range(epochs):
    model.train()
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs).logits
        loss = criterion(outputs, labels)
        loss.backward(); optimizer.step()
    
    # Validation
    model.eval(); all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs).logits
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy()); all_labels.extend(labels.cpu().numpy())
    # Metrics
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    rec = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    print(f"Epoch {epoch+1}: Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}")
    
    # Save best model
    if f1 > best_f1:
        best_f1 = f1
        torch.save(model.state_dict(), "Model/biomedclip_brain_cancer_best.pth")

# -------------------------
# Final Evaluation
# -------------------------
cm = confusion_matrix(all_labels, all_preds)
sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_to_idx.keys(), yticklabels=class_to_idx.keys())
plt.show()