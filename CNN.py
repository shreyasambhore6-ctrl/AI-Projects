import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
xy = np.loadtxt('fashion-mnist_train.csv', dtype=np.float32, delimiter=",", skiprows=1)
X = xy[ : , 1:]
y = xy[ : , [0]]
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

class MNISTf(Dataset):
    def __init__(self, X, Y):
       
        self.x = torch.from_numpy(X).reshape(-1, 1, 28, 28)
        self.y = torch.from_numpy(Y)
        self.n_sample = X.shape[0]
        self.y = torch.from_numpy(Y).long().reshape(-1)
 
    def __getitem__(self, index):
        return self.x[index] , self.y[index]
    def __len__(self):
        return len(self.x)

train_dataset = MNISTf(x_train, y_train)
test_dataset = MNISTf(x_test, y_test)
train_loader = DataLoader(dataset=train_dataset, batch_size=32, shuffle=True, num_workers=0)
test_loader = DataLoader(dataset=test_dataset, batch_size=32, shuffle=True, num_workers=0)

class ConvNN(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_features, 32,kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64,kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(7*7*64,128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

epoch = 100

model = ConvNN(1)
model = model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

for epoch in range(epoch):
    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        output = model(images)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        print(f" loss : {loss}")



