# Visual search

CPU-friendly **catalog image embeddings** + **FAISS** retrieval. See `PROJECT_PLAN.md` for scope and phases.

## MVP (Phase 1)

**Input:** `data/catalog.csv` + files under `data/images/`.  
**Output:** `artifacts/index.faiss` + `artifacts/id_map.json`.

### Setup

```bash
cd /path/to/visual-search
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Optional: copy `.env.example` to `.env` and adjust paths (defaults match this repo layout).

### Build the index

```bash
python scripts/build_index.py
```

Uses **DINOv2 ViT-B/14** via `torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")` — the same setup as `visual-search.ipynb` (Resize 256 → CenterCrop 224 → ImageNet normalize, L2-normalized features, **768**-dim). **FAISS** uses **inner product** on those unit vectors (= cosine similarity). The first run downloads DINOv2 weights (needs network).

**Re-build** `artifacts/` after switching models (`python scripts/build_index.py`).

Optional **timm** backbones (e.g. `VISUAL_SEARCH_MODEL_NAME=resnet50`): install extras with `pip install -e ".[dev,timm]"`.

### Quick search sanity check

```bash
python scripts/sanity_search.py
```

Uses the **first row** of `catalog.csv` as the query; the matching `id` should appear at **rank 1** with score near **1.0**.

### Run tests

```bash
pytest
```

## Phase 2 — HTTP API

Requires **built artifacts** (`python scripts/build_index.py` first).

```bash
# from repo root, venv activated
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- **Docs:** http://127.0.0.1:8000/docs  
- **Health:** `curl -s http://127.0.0.1:8000/health`  
- **Search:** `curl -s -F "file=@data/images/10026.jpg" "http://127.0.0.1:8000/search?k=5"`

**Optional text (like the notebook hybrid guard):** send multipart field `query` next to `file`. The API parses intent (spaCy `en_core_web_sm` if installed — `pip install -e ".[nlp]"` then `python -m spacy download en_core_web_sm`, else a small naive fallback). **Category filtering** only applies when `catalog.csv` includes an **`article_type`** column whose values match the fashion taxonomy (e.g. `Dresses`, `Casual Shoes`); otherwise you get `text_mode: "visual_only"` and the same order as image-only search.

```bash
curl -s -F "file=@data/images/10026.jpg" -F "query=find these shoes" "http://127.0.0.1:8000/search?k=5"
```

**Optional crop (notebook Stage II, lighter than Grounding DINO):** set `VISUAL_SEARCH_GROUNDING_BACKEND=owlvit` and install `pip install -e ".[grounding]"`. Uses **OWL-ViT** (`google/owlvit-base-patch32` by default) for zero-shot boxes from the parsed category (e.g. *shoe* → `"a photo of a shoe"`), then **DINOv2** runs on the **crop**. Still costs extra CPU vs image-only; tune `VISUAL_SEARCH_GROUNDING_MAX_LONG_EDGE` (default 640) to trade speed vs accuracy.

Optional: `VISUAL_SEARCH_MAX_UPLOAD_BYTES`, `VISUAL_SEARCH_FAISS_OVERSAMPLE` (default 8), grounding envs in `.env.example`.

### API tests (needs index + sample image)

```bash
pytest tests/test_api.py -q
```
