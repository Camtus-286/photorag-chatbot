# flickr-search

Image search over Flickr8k using CLIP + BM25, plus a small RAG chatbot (PhotoRAG) that answers questions based on the captions of the retrieved images.

## What's inside
- `app/search.py` — hybrid search: fuses T2I, T2T (CLIP) and BM25 with Reciprocal Rank Fusion (RRF). Embeddings for 1,000 images and 4,999 captions are loaded directly from `artifacts/embeddings/*.npy` into numpy, and every query ranks the full collection. Also supports image-to-image search.
- `app/chat.py` — the chatbot. On each turn, a short LLM router decides whether the message needs a new image search, is a question about the images currently shown, or is small talk. The captions of the relevant images are then passed to the LLM to write the answer.
- `app/api.py` — FastAPI with the endpoints `/health`, `/search`, `/ask`, `/search_image`.
- `app/ui.py` — Streamlit chat interface: a single chat box, with saved conversations in the sidebar (stored as JSON in `chats/`).
- `notebooks/` — EDA, ground-truth construction, baseline and ablation study.
- `eval/` — end-to-end evaluation: sends test cases to `/ask` and measures router accuracy and Hit@k (`python3 eval/eval_system.py`, with the API running).

## LLM configuration
The chatbot works with any OpenAI-compatible endpoint. Create a `.env` file in the project root:

```
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=your-api-key
LLM_MODEL=your-model-name
```

The demo uses Groq's free tier. To run the LLM locally, point `LLM_BASE_URL` to Ollama instead (`http://localhost:11434/v1`).

## How to run
The `data/` and `artifacts/` folders are not included in the repo, so on the first run you need to go through steps 2–5 to regenerate them.

1. `pip install -r requirements.txt`
2. `notebooks/01_eda.ipynb` — download the dataset from Hugging Face, export images + metadata
3. `notebooks/02_ground_truth.ipynb` — build the ground truth
4. `notebooks/03_baseline.ipynb` — encode with CLIP, check the embeddings
5. `notebooks/04_ablation.ipynb` — compare 6 retrieval methods
6. `python3 -m uvicorn app.api:app` — start the API (auto-generated docs at http://127.0.0.1:8000/docs)
7. In another terminal: `python3 -m streamlit run app/ui.py` — open the UI

To try the chatbot quickly in the terminal, without the API or UI: `python3 -m app.chat`

## Limitations
- Only English queries are supported, and search covers only the 1,000 images of the test split.
- The chatbot cannot see the images; it only reads their captions. If a detail isn't mentioned in any caption, it will say it has no information.
- Search always returns k images, even when none are relevant; recognizing that "no suitable image was found" is left to the LLM.
