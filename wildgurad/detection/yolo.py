from ultralytics import YOLO

# Load your custom trained model (update path to your .pt file)
model = YOLO("detection/best.pt")

# def predict_image(image_path):
#     results = model(image_path)
#     return results
def predict_image(image_path, conf=0.5):
    """
    conf: confidence threshold (0 to 1)
    """
    results = model(image_path, conf=conf)  # set confidence here
    return results