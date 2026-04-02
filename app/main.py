from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
import io
from predict import predict

app = FastAPI(title="Village Image Classification API")
ALLOWED_TYPES = ["image/jpeg", "image/png"]

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported file type. Use JPG or PNG.")
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    category, confidence = predict(image)
    return {"category": category, "confidence": round(confidence,2), "status": "success"}