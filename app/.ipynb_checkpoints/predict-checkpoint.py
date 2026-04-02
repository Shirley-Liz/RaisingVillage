import torch
import torch.nn.functional as F
from model_loader import load_model, classes
from utils import preprocess_image

model = load_model()

def predict(image):
    image = preprocess_image(image)
    with torch.no_grad():
        outputs = model(image)
        probs = F.softmax(outputs, dim=1)
        confidence, pred = torch.max(probs, 1)
    return classes[pred.item()], float(confidence.item())