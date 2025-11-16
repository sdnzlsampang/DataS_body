from flask import Flask, render_template, request
import os, pickle, torch
import torch.nn.functional as F
from PIL import Image
import clip

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load CLIP model
model, preprocess = clip.load("ViT-B/32", device="cpu")

# Load saved embeddings (if any)
embeddings_file = "embeddings.pkl"
if os.path.exists(embeddings_file):
    with open(embeddings_file, "rb") as f:
        saved_embeddings = pickle.load(f)
else:
    saved_embeddings = {}
    

def embed_image(image_path):
    image = preprocess(Image.open(image_path)).unsqueeze(0)
    with torch.no_grad():
        return model.encode_image(image).cpu()


@app.route("/")
def index():
    return render_template("upload.html")


@app.route("/upload", methods=["POST"])
def upload():
    file = request.files["image"]
    if not file:
        return "No file uploaded."

    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    new_emb = embed_image(path)

    # Check similarity
    for fname, emb in saved_embeddings.items():
        sim = F.cosine_similarity(new_emb, emb).item()

        if sim > 0.90:     # similarity threshold
            os.remove(path)
            return f"Duplicate detected! Similar to: {fname} (similarity={sim:.2f})"

    # Save embedding
    saved_embeddings[file.filename] = new_emb
    with open(embeddings_file, "wb") as f:
        pickle.dump(saved_embeddings, f)

    return "Upload successful! No duplicates detected."


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
