# Vexoo Labs AI Engineer Assignment

This project provides a complete, structural, and robust solution for the AI Engineer Assignment by Vexoo Labs. 

## 📂 Project Structure
```text
vexoo_assignment/
│
├── ingestion/
│   ├── __init__.py
│   ├── sliding_window.py     # Sliding window algorithms supporting 2-page chunks
│   ├── knowledge_pyramid.py  # 4-layer Knowledge Builder handling rule-based taxonomy
│   ├── retriever.py          # Semantic similarity matching + intelligent Router logic
│
├── training/
│   ├── __init__.py 
│   ├── train_gsm8k.py        # HF GSM8K Loading + LoRA Peft implementation
│   ├── evaluate.py           # Evaluation wrapper utilities
│
├── utils/
│   ├── __init__.py
│   ├── tokenizer.py          # Modular text tokenization
│
├── main.py                   # Central FastAPI web application layer
├── requirements.txt
├── README.md
```

## 🛠️ Step-by-Step Local Setup

Ensure that you have Python 3.10+ installed on your computer. Follow these steps explicitly in a local terminal on Windows:

### 1. Initialize a Virtual Environment
```bash
python -m venv venv
.\venv\Scripts\activate
```
*(You should see `(venv)` prefixed in your terminal once activated).*

### 2. Install Project Dependencies
Run the install command to configure your environment.
```bash
pip install -r requirements.txt
```
*Tip: If you encounter `ModuleNotFoundError: datasets` later on, it typically means your virtual environment dropped activation. Reactivate it and ensure `pip install datasets` was executed.*

---

## 🚀 Execution Commands

### Part 1: Start the Ingestion & Routing System (FastAPI)
Launch the API to interact with the Knowledge Pyramid.
```bash
uvicorn main:app --reload
```
Once initialized, visit **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)** to test the execution using Swagger UI.

**Example Ingestion (cURL):**
```bash
curl -X POST "http://127.0.0.1:8000/ingest" -H "Content-Type: application/json" -d "{\"text\": \"In legal processes within the judicial court system, the fine calculation often requires direct mathematical systems or dedicated equations calculating risk.\"}" 
```

**Example Query (cURL):**
```bash
curl -X POST "http://127.0.0.1:8000/query" -H "Content-Type: application/json" -d "{\"query\": \"How do courts define judicial risk sum equations?\"}"
```
*The plugin adapter will detect `court`/`sum` keywords to fire either the Math or Legal sub-handlers directly mapped within `retriever.py`.*

---

### Part 2: Model Training Script 
Launch the training simulation utilizing HF Transformers, loading our segmented GSM8K rows (3000 train / 1000 test).

```bash
python -m training.train_gsm8k
```
By default, this module points to `distilgpt2` to simulate successful operations without inducing CUDA Out-Of-Memory errors on restricted machines. However, you can seamlessly migrate it to `meta-llama/Llama-3.2-1B` in `training/train_gsm8k.py` simply by swapping the `model_name` string (ensure you are authenticated into the Hugging Face CLI for restricted models like LLaMA 3.2).

---

## ☁️ Deployment Architecture (Render / Railway / HF Spaces)

To set up a live domain for public inference using Render:

1. Connect this project folder natively into a new repository on GitHub.
2. Sign up on [Render.com](https://render.com/).
3. In your dashboard, click **New > Web Service** and select your GitHub repository.
4. Input **Build Command**:
   ```bash
   pip install -r requirements.txt
   ```
5. Input **Start Command**:
   ```bash
   uvicorn main:app --host 0.0.0.0 --port $PORT
   ```
6. Hit **Deploy**. The platform will issue SSL certificates, expose your public endpoint, and continuously deploy updates natively from branch pushes.
