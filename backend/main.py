from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import io
import os

app = FastAPI(title="Plant Disease Classifier API")

# 1. Define the 13 classes exactly as the model learned them
CLASSES = [
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 
    'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot', 
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 
    'Tomato___healthy'
]

# 2. Load the model on startup
device = torch.device("cpu") # We will run inference on CPU for the API
model = models.efficientnet_b0()
num_ftrs = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_ftrs, len(CLASSES))

# Path to the model we downloaded from GitHub
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "plant_disease_model.pth")
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# 3. Define the image transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@app.get("/")
def read_root():
    return {"message": "Plant Disease Classifier API is running!"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Check if file is an image
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")
    
    try:
        # Read image
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        # Preprocess
        tensor = transform(image).unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            confidence, predicted_idx = torch.max(probabilities, 0)
            
        disease = CLASSES[predicted_idx.item()]
        conf_score = confidence.item()
        
        # Confidence Threshold
        if conf_score < 0.60:
            return {
                "status": "uncertain",
                "message": "The model is not confident about this image. Please try a clearer photo.",
                "confidence": round(conf_score * 100, 2)
            }

        return {
            "status": "success",
            "disease": disease,
            "confidence": round(conf_score * 100, 2)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))