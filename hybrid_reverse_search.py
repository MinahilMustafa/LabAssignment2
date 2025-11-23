import os, io, time, json, requests, faiss, torch
import numpy as np
from bs4 import BeautifulSoup
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from tqdm import tqdm
from fastapi import FastAPI, UploadFile, File, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware


MONGO_URI = "mongodb+srv://MinahilMustafa:minahil123@cluster0.gy3prod.mongodb.net/?appName=Cluster0"

DB = "nips_db"
COL = "papers"

client = MongoClient(MONGO_URI)
db = client[DB]
col = db[COL]

device = "cuda" if torch.cuda.is_available() else "cpu"

text_model = SentenceTransformer("all-MiniLM-L6-v2")

clip_model_name = "openai/clip-vit-base-patch32"
clip_model = CLIPModel.from_pretrained(clip_model_name).to(device)
clip_proc = CLIPProcessor.from_pretrained(clip_model_name)

app = FastAPI(
    title="Hybrid & Reverse Image Search (FastAPI)",
    description="NeurIPS 2024 hybrid search + reverse image search system",
    version="2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("data", exist_ok=True)
os.makedirs("data/images", exist_ok=True)


def scrape_neurips_2024():
    base = "https://papers.nips.cc/paper_files/paper/2024"
    print("Scraping NeurIPS 2024 papers…")

    resp = requests.get(base, timeout=30)
    soup = BeautifulSoup(resp.text, "html.parser")

    links = soup.select("a[href*='-Abstract-']")
    seen, count = set(), 0

    for a in links:
        href = a.get("href")
        if not href or href in seen:
            continue

        seen.add(href)
        full = href if href.startswith("http") else ("https://papers.nips.cc" + href)

        try:
            r = requests.get(full, timeout=20)
            ps = BeautifulSoup(r.text, "html.parser")

            title_tag = ps.find("h2")
            title = title_tag.text.strip() if title_tag else a.text.strip()

            authors = [ae.text.strip() for ae in ps.select(".authors a")]

            if not authors:
                p = ps.find("p")
                if p:
                    authors = [x.strip() for x in p.text.split(",")[:10]]

            doc = {
                "title": title,
                "authors": authors,
                "link": full,
                "source": "neurips2024"
            }

            col.update_one({"link": full}, {"$set": doc}, upsert=True)
            count += 1
            time.sleep(0.2)

        except Exception as e:
            print("Skip:", full, e)

    print(f"Scraped {count} papers.")


def embed_texts():
    docs = list(col.find({}))
    if not docs:
        print("No documents found in DB. Run scraper first.")
        return

    texts, ids = [], []
    for d in docs:
        title = d.get("title", "")
        authors = ", ".join(d.get("authors", []))
        texts.append(f"{title} | {authors}")
        ids.append(d["_id"])

    print("Encoding text embeddings…")
    embs = text_model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    for i, _id in enumerate(ids):
        col.update_one({"_id": _id}, {"$set": {"text_embedding": embs[i].tolist()}})

    col.create_index([("title", "text"), ("authors", "text")])
    print("Text embeddings saved.")

def embed_images():
    folder = "data/images"
    files = [f for f in os.listdir(folder)
             if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    if not files:
        print("Add images to data/images/")
        return

    paths, embs = [], []
    print("Encoding images with CLIP…")

    for fname in tqdm(files):
        p = os.path.join(folder, fname)
        img = Image.open(p).convert("RGB")

        inputs = clip_proc(images=img, return_tensors="pt").to(device)

        with torch.no_grad():
            emb = clip_model.get_image_features(**inputs)
            emb = emb / emb.norm(p=2, dim=-1, keepdim=True)

        embs.append(emb.cpu().numpy()[0])
        paths.append(p)

    embs = np.vstack(embs).astype("float32")
    np.save("data/image_embeddings.npy", embs)

    with open("data/image_paths.json", "w") as f:
        json.dump(paths, f)

    faiss.normalize_L2(embs)
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)

    faiss.write_index(index, "data/image_index.faiss")

    print(f"Saved {len(paths)} image embeddings.")

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

@app.get("/search")
async def hybrid_search(q: str = Query(...)):
    docs = list(
        col.find(
            {"$text": {"$search": q}},
            {"score": {"$meta": "textScore"}}
        )
        .sort([("score", {"$meta": "textScore"})])
        .limit(100)
    )

    if not docs:
        return {"results": []}

    q_emb = text_model.encode([q])[0]

    for d in docs:
        emb = np.array(d.get("text_embedding"))
        d["score_vec"] = cosine(q_emb, emb)

    docs = sorted(docs, key=lambda x: x.get("score_vec", 0), reverse=True)

    results = [
        {
            "title": d["title"],
            "authors": d.get("authors", []),
            "link": d["link"],
            "score": round(d.get("score_vec", 0), 3),
        }
        for d in docs[:20]
    ]

    return {"results": results}

@app.post("/reverse-image")
async def reverse_image(file: UploadFile = File(...)):
    data = await file.read()
    img = Image.open(io.BytesIO(data)).convert("RGB")

    inputs = clip_proc(images=img, return_tensors="pt").to(device)

    with torch.no_grad():
        q = clip_model.get_image_features(**inputs)
        q = q / q.norm(p=2, dim=-1, keepdim=True)

    q = q.cpu().numpy().astype("float32")
    faiss.normalize_L2(q)

    index = faiss.read_index("data/image_index.faiss")
    paths = json.load(open("data/image_paths.json"))

    D, I = index.search(q, k=5)

    res = [
        {"path": paths[int(i)], "score": float(D[0][j])}
        for j, i in enumerate(I[0])
    ]

    return {"results": res}

@app.get("/")
async def root():
    return {"status": "OK", "message": "API running successfully "}


if __name__ == "__main__":
    import argparse, uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--scrape", action="store_true")
    parser.add_argument("--embed-texts", action="store_true")
    parser.add_argument("--embed-images", action="store_true")
    parser.add_argument("--run-server", action="store_true")
    args = parser.parse_args()

    if args.scrape:
        scrape_neurips_2024()
    if args.embed_texts:
        embed_texts()
    if args.embed_images:
        embed_images()
    if args.run_server:
        print("FastAPI running on http://127.0.0.1:8000")
        uvicorn.run(app, host="0.0.0.0", port=8000)
