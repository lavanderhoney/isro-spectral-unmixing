import torch.nn as nn
import torch.nn.functional as F


class SpectralCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(SpectralCNN, self).__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(64)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)

        self.dropout = nn.Dropout(0.4)
        self.fc1 = nn.Linear(3456, 128)  # after 2 pool layers
        self.fc2 = nn.Linear(128, num_classes)

        self.pool = nn.MaxPool1d(2)

    def forward(self, x):
        # x: (B, 1, 109)
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # (B, 32, 54)
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # (B, 64, 27)
        x = F.relu(self.bn3(self.conv3(x)))             # (B, 128, 27)
        x = x.flatten(1)
        x = self.dropout(F.relu(self.fc1(x)))        # (B, 128)
        return self.fc2(x)
