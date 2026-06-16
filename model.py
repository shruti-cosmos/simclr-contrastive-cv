import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

class SimCLR(nn.Module):
    def __init__(self, projection_dim=64):
        super().__init__()
        base_model = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.encoder = nn.Sequential(*list(base_model.children())[:-1])

        input_dim = base_model.fc.in_features
        self.projector = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, projection_dim)
        )

    def forward(self, x):
        h = self.encoder(x)
        h = h.view(x.size(0), -1)  # Flatten to 2D matrix
        z = self.projector(h)
        return F.normalize(z, dim=1)
