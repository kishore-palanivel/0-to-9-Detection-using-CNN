import torch
from torch import nn


class DigitCNN(nn.Module):
    """Small 11-class network: digits plus explicit background/unknown class."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(48, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64*4*4, 96), nn.ReLU())
        self.classifier = nn.Sequential(nn.Dropout(.25), nn.Linear(96, 11))

    def forward(self, x, embedding=False):
        z = self.features(x)
        logits = self.classifier(z)
        return (logits, z) if embedding else logits


class OriginalCNN(nn.Module):
    """Exact original architecture for reproducible baseline measurements."""
    def __init__(self):
        super().__init__()
        self.conv_layers = nn.Sequential(nn.Conv2d(1,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1),nn.ReLU(),nn.MaxPool2d(2))
        self.fc_layers = nn.Sequential(nn.Flatten(),nn.Linear(128*8*8,256),nn.ReLU(),nn.Dropout(.5),nn.Linear(256,10))

    def forward(self,x):
        return self.fc_layers(self.conv_layers(x))


class RobustDigitCNN(nn.Module):
    """40-pixel recognizer; group normalization avoids running-statistic drift."""
    def __init__(self, image_size=40):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(1,16,3,padding=1),nn.GroupNorm(4,16),nn.ReLU(),
            nn.Conv2d(16,24,3,padding=1),nn.GroupNorm(4,24),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(24,40,3,padding=1),nn.GroupNorm(5,40),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(40,64,3,padding=1),nn.GroupNorm(8,64),nn.ReLU(),nn.MaxPool2d(2),
            nn.Flatten(),nn.Linear(64*(image_size//8)**2,96),nn.ReLU())
        self.classifier=nn.Sequential(nn.Dropout(.2),nn.Linear(96,11))

    def forward(self,x,embedding=False):
        z=self.features(x); logits=self.classifier(z)
        return (logits,z) if embedding else logits


def model_for_checkpoint(checkpoint):
    architecture=checkpoint.get('architecture')
    if architecture=='DigitCNN-v1-11class': return DigitCNN()
    if architecture=='RobustDigitCNN-v2-11class':
        return RobustDigitCNN(checkpoint['config']['image_size'])
    raise ValueError('Unsupported model architecture')
