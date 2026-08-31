import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

app = FastAPI(title="Style Translator API")

# Allow CORS for local testing if needed
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "./flan-t5-style-translator-final"

print("Loading model... This might take a moment.")
if not os.path.exists(MODEL_PATH):
    print(f"WARNING: Model path '{MODEL_PATH}' does not exist.")
    print("Please ensure your 'flan-t5-style-translator-final' folder is in the same directory as this script.")

# Detect GPU if available for faster inference
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

try:
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    print("Tokenizer loaded. Loading model...")
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH, low_cpu_mem_usage=True)
    print("Model loaded into RAM. Moving to device...")
    model = model.to(device)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    tokenizer = None
    model = None

print("Done with model loading block.")

class TransformRequest(BaseModel):
    text: str
    style: str

# Define styles and their corresponding prefixes
PREFIXES = {
    "client": "to_client: ",
    "developer": "to_dev: ",
    "executive": "to_executive: "
}

@app.post("/generate")
def generate_text(req: TransformRequest):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Model is not loaded properly.")

    if req.style not in PREFIXES:
        raise HTTPException(status_code=400, detail="Invalid style selected.")
        
    # Append the prefix to the input text
    prefix = PREFIXES[req.style]
    input_text = prefix + req.text
    
    # Tokenize and move to device
    inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True).to(device)
    
    # Generate output
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=512,
            num_beams=4,
            early_stopping=True
        )
    
    # Decode result
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    return {"result": result}

# Serve the index.html directly on the root endpoint
@app.get("/", response_class=HTMLResponse)
def read_root():
    html_path = "index.html"
    if not os.path.exists(html_path):
        raise HTTPException(status_code=404, detail="index.html not found.")
        
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
