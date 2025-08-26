from ultralytics import YOLO

# Load your custom trained model (update path to your .pt file)
model = YOLO("detection/best.pt")

def predict_image(image_path):
    results = model(image_path)
    return results
