###1.라이브러리 불러오기

import torch
import torch.nn as nn
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
##나의 이미지 가져오기 위한 라이브러리
from PIL import Image
import numpy as np

###2.데이터 준비

# 1. Transform
transform = transforms.ToTensor()
# 2. Download MNIST
train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)
test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# 3. Check data
print("Train data X:", train_dataset.data.shape)
print("Train data Y:", train_dataset.targets.shape)
# original data
print(train_dataset.data[0].shape)
print(train_dataset.targets[0].shape)

from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F

###3.데이터 전처리 과정

# 1. Normalize Image Data
X_train = train_dataset.data.float() / 255.0
X_test = test_dataset.data.float() / 255.0

# 2. One-hot Encoding
y_train = F.one_hot(train_dataset.targets, num_classes=10).float()
y_test = F.one_hot(test_dataset.targets, num_classes=10).float()

# 3. Create TensorDataset
train_data = TensorDataset(X_train, y_train)
test_data = TensorDataset(X_test, y_test)

# 4. Create DataLoader
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

# 5. Check Batch
images, labels = next(iter(train_loader))

print(images.shape)  # (64, 28, 28)
print(labels.shape)  # (64, 10)

### 4. Visualize
# plt.imshow(image.squeeze(), cmap="gray")
# plt.title(f"Label: {label}")
# plt.show()

###4.MLP 모델 설계

# 6. Construct the MLP
# nn.Linear(28 * 28, 128) + nn.Tanh() : Perceptron layer
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 512),
    nn.Tanh(),
    nn.Linear(512, 10),
    nn.Softmax(dim=1)
)

###5.모델 학습

EPOCHS = 10 # 10번 반복
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # 학습률    
for epoch in range(EPOCHS):
    total_loss = 0.0

    for images, labels in train_loader:

        # Forward propagation
        outputs = model(images) # 순전파

        # Cross-Entropy between probabilities and One-hot labels
        loss = -torch.sum(
            labels * torch.log(outputs.clamp_min(1e-8)),
            dim=1
        ).mean() # Loss 계산

        # Backpropagation
        optimizer.zero_grad() # 이전 기울기 초기화
        loss.backward() # 역전파
        optimizer.step() # 가중치 업데이트

        total_loss += loss.item()
    train_loss = total_loss / len(train_loader)
    
    # -------------------------
    # Validation(6.모델 성능 평가)
    # -------------------------- 
    
    model.eval()

    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            # Forward propagation
            outputs = model(images)

            # Cross-Entropy Loss
            loss = -torch.sum(
                labels * torch.log(outputs.clamp_min(1e-8)),
                dim=1
            ).mean()

            val_loss += loss.item()

            # Predicted and Ground-truth Labels (정확도 계산)
            predicted = torch.argmax(outputs, dim=1)
            ground_truth = torch.argmax(labels, dim=1)

            correct += (predicted == ground_truth).sum().item()
            total += labels.size(0)

    val_loss /= len(test_loader)
    val_accuracy = 100 * correct / total # 정확도

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )

    print(f"Epoch {epoch+1}: Loss = {total_loss / len(train_loader):.4f}")


# -------------------------
# Prediction Visualization(7.예측결과 시각화)
# -------------------------
model.eval()

test_images, labels = next(iter(test_loader)) ## MNIST 테스트 데이터에서 이미지 가져옴

with torch.no_grad():
    outputs = model(test_images) ## 이미지 출력
    predicted = torch.argmax(outputs, dim=1)
    ground_truth = torch.argmax(labels, dim=1)

plt.figure(figsize=(15, 5))

for i in range(10):

    plt.subplot(2, 5, i + 1)

    plt.imshow(test_images[i].squeeze(), cmap="gray")

    plt.title(
        f"Predicted: {predicted[i].item()}\n"
        f"Actual: {ground_truth[i].item()}",
        color="green" if predicted[i] == ground_truth[i] else "red"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()


##나의 모델
model_student = nn.Sequential(
    ## CNN 사용
    nn.Conv2d(1, 16, kernel_size = 3, padding = 1),
    nn.ReLU(),
    
    nn.Conv2d(16, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    
    nn.Flatten(),   
    
    ## MLP 사용
    nn.Linear(32 * 28 * 28, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
    nn.Softmax(dim=1)
   
)
## batch size를 128로 바꿔서 학습 속도 향상
train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
test_loader = DataLoader(test_data, batch_size=128, shuffle=False)

EPOCHS = 10
optimizer_student = torch.optim.AdamW(model_student.parameters(), lr=0.0005, weight_decay=0.01)  # 학습률

for epoch in range(EPOCHS):
    model_student.train()
    total_loss = 0.0

    for images, labels in train_loader:

        images = images.unsqueeze(1)

        # Forward propagation
        outputs = model_student(images)

        # Cross-Entropy between probabilities and One-hot labels
        loss = -torch.sum(
            labels * torch.log(outputs.clamp_min(1e-8)),
            dim=1
        ).mean()

        # Backpropagation
        optimizer_student.zero_grad()
        loss.backward()
        optimizer_student.step()

        total_loss += loss.item()

    train_loss = total_loss / len(train_loader)

    # -------------------------
    # Validation
    # -------------------------
    model_student.eval()

    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            # CNN Input
            images = images.unsqueeze(1)

            # Forward propagation
            outputs = model_student(images)

            # Cross-Entropy Loss
            loss = -torch.sum(
                labels * torch.log(outputs.clamp_min(1e-8)),
                dim=1
            ).mean()

            val_loss += loss.item()

            # Predicted and Ground-truth Labels
            predicted = torch.argmax(outputs, dim=1)
            ground_truth = torch.argmax(labels, dim=1)

            correct += (predicted == ground_truth).sum().item()
            total += labels.size(0)

    val_loss /= len(test_loader)
    val_accuracy = 100 * correct / total

    print(
        f"Student Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )

    print(f"Student Epoch {epoch+1}: Loss = {total_loss / len(train_loader):.4f}")

# -------------------------
# Prediction Visualization(내 손글씨 숫자 이미지 출력함수)
# -------------------------
model_student.eval()

## 내 이미지 출력하는 코드
test_images = []

## 내 이미지는 MNIST가 아닌 data/My_Images 폴더에 있으므로 코드 교체
for i in range(10):
    image = Image.open(f"./data/My_Images/{i}.jpg").convert("L")
    image = image.resize((28, 28), Image.Resampling.LANCZOS)

    image_array = np.array(image, dtype=np.float32) / 255.0
    ##나의 사진은 흰 배경에 검은 글씨 이므로 검은 배경에 흰 글자로 바꾸는 과정
    image_array = 1.0 - image_array 

    test_images.append(torch.tensor(image_array))

test_images = torch.stack(test_images)
ground_truth = torch.arange(10)

## 모델 예측 부분
with torch.no_grad():
    outputs = model_student(test_images.unsqueeze(1))
    predicted = torch.argmax(outputs, dim=1)

plt.figure(figsize=(15, 5))

for i in range(10):

    plt.subplot(2, 5, i + 1)

    plt.imshow(test_images[i].squeeze(), cmap="gray")

    plt.title(
        f"Predicted: {predicted[i].item()}\n"
        f"Actual: {ground_truth[i].item()}",
        color="green" if predicted[i] == ground_truth[i] else "red"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()
