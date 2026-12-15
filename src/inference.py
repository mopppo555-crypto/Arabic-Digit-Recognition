from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from src.models.cnn import CustomCNN
from src.models.resnet import build_resnet18

TRANSFORM = transforms.Compose([
    transforms.ToPILImage(), transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)), transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))
])

def load_model(model_name, checkpoint_path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = CustomCNN() if model_name == "cnn" else build_resnet18(pretrained=False)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, device

@torch.inference_mode()
def predict_array(image_array, model, device):
    tensor = TRANSFORM(image_array).unsqueeze(0).to(device)
    probabilities = torch.softmax(model(tensor), dim=1)[0]
    confidence, label = probabilities.max(dim=0)
    return int(label.item()), float(confidence.item()), probabilities.cpu().tolist()
