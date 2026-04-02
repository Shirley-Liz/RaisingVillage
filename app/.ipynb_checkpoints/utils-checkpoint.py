from torchvision import transforms
from PIL import Image

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

def preprocess_image(image: Image.Image):
    image = transform(image).unsqueeze(0)  # add batch dimension
    return image