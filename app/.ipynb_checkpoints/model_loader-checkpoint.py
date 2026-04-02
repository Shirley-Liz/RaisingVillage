import torch
import torch.nn as nn
from torchvision import models

MODEL_PATH = "model/best_model.pth"
classes = ["Compost","Goat-sheep-pen","guinea-pig-shelter","Liquid-organic",
           "Organic","Pigsty","Poultry-house","Tippytap","vsla"]

device = torch.device("cpu")

def load_model():
    model = models.resnet18(pretrained=False)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, len(classes))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model