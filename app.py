from flask import Flask, request, jsonify, render_template
import os
import shutil
import atexit
import logging
import re
import requests
from dotenv import load_dotenv

# -----------------------------------
# Disable GPU / Torch usage entirely
# -----------------------------------
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # disable CUDA completely

# -----------------------------------
# Imports (No Torch)
# -----------------------------------
try:
    from langchain_huggingface import HuggingFaceEmbeddings  # lightweight, no torch required
    from langchain_community.vectorstores import Chroma
    from langchain_core.prompts import PromptTemplate
    LANGCHAIN_AVAILABLE = True
except ImportError as e:
    print(f"LangChain imports failed: {e}")
    LANGCHAIN_AVAILABLE = False

# -----------------------------------
# Load environment variables
# -----------------------------------
load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "mistralai/mistral-7b-instruct:free")
SAMPLE_FILE = os.getenv("SAMPLE_FILE", "sample2.txt")
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db")
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "30"))

# -----------------------------------
# Flask app setup
# -----------------------------------
app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fintax")

vectorstore = None
retriever = None

# -----------------------------------
# Cleanup on exit
# -----------------------------------
def cleanup_chroma_db():
    global vectorstore, retriever
    try:
        vectorstore = None
        retriever = None
        if os.path.exists(CHROMA_DB_PATH):
            shutil.rmtree(CHROMA_DB_PATH, ignore_errors=True)
            logger.info("Removed Chroma DB directory on exit.")
    except Exception as e:
        logger.exception("Error during cleanup: %s", e)

atexit.register(cleanup_chroma_db)

# -----------------------------------
# Lightweight semantic chunking
# -----------------------------------
"""
def semantic_chunking(text, max_chunk_size=500):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, current = [], ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(current) + len(sent) + 1 <= max_chunk_size:
            current += " " + sent if current else sent
        else:
            chunks.append(current.strip())
            current = sent
    if current:
        chunks.append(current.strip())
    return chunks


# -----------------------------------
# Optional spaCy sentence-based chunking (safe)
# -----------------------------------
try:
    import spacy
except Exception:
    spacy = None

# Try to load the small English model lazily; if it's not available we'll fall back.
_nlp = None
SPACY_AVAILABLE = False
if spacy is not None:
    try:
        # Attempt to load the common small model. This will fail if the model hasn't been
        # installed (use: `python -m spacy download en_core_web_sm`). We avoid forcing
        # a download here to keep import-time side-effects minimal.
        _nlp = spacy.load("en_core_web_sm")
        SPACY_AVAILABLE = True
    except Exception as e:
        _nlp = None
        SPACY_AVAILABLE = False
        logger.warning("spaCy model 'en_core_web_sm' not available: %s", e)


def sentence_chunk(text: str):
    Return a list of sentence strings for `text`.

    Uses spaCy's sentence boundary detection when available. Otherwise falls back to
    a simple regex-based split that approximates sentence boundaries.
    
    if not text:
        return []

    if SPACY_AVAILABLE and _nlp is not None:
        doc = _nlp(text)
        return [sent.text.strip() for sent in doc.sents if sent.text.strip()]

    # Fallback: split on punctuation followed by whitespace
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


def get_sentence_chunks_from_sample(sample_file: str = SAMPLE_FILE):
    Load the configured sample file and return sentence chunks.

    Raises FileNotFoundError if the sample file does not exist.
    
    if not os.path.exists(sample_file):
        raise FileNotFoundError(f"Sample file not found: {sample_file}")
    with open(sample_file, "r", encoding="utf-8") as f:
        text = f.read()
    return sentence_chunk(text)


def print_sentence_chunks_of_sample(sample_file: str = SAMPLE_FILE):
    Utility to log sentence chunks for the sample file (call manually).

    This will not run automatically on import to avoid heavy model loads or noisy output.
    
    try:
        chunks = get_sentence_chunks_from_sample(sample_file)
        for i, c in enumerate(chunks, start=1):
            logger.info("Sentence %d: %s", i, c)
    except Exception as e:
        logger.exception("Failed to get/print sentence chunks: %s", e)
"""


# -----------------------------------
# Initialize Chroma DB (No Torch Embeddings)
# -----------------------------------
def initialize_chroma_db(persist_directory=CHROMA_DB_PATH, sample_file=SAMPLE_FILE, chunk_size=500):
    global vectorstore, retriever

    if not LANGCHAIN_AVAILABLE:
        logger.error("LangChain not available — skipping DB init.")
        return None

    # Reset previous DB
    if os.path.exists(persist_directory):
        shutil.rmtree(persist_directory, ignore_errors=True)

    if not os.path.exists(sample_file):
        logger.warning(f"{sample_file} not found — skipping embedding.")
        return None

    with open(sample_file, "r", encoding="utf-8") as f:
        text = f.read()

    if not text.strip():
        logger.warning("Sample file is empty.")
        return None

    chunks = semantic_chunking(text, max_chunk_size=chunk_size)
    metadatas = [{"source": os.path.basename(sample_file), "chunk_index": i} for i in range(len(chunks))]

    try:
        # ----------------------------
        # No Torch — Use CPU-safe embeddings
        # ----------------------------
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-MiniLM-L3-v2")

        vectorstore = Chroma.from_texts(
            texts=chunks,
            embedding=embeddings,
            persist_directory=persist_directory,
            metadatas=metadatas
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        logger.info(f"✅ Indexed {len(chunks)} text chunks (No Torch).")
        return vectorstore

    except Exception as e:
        logger.error(f"Embedding creation failed: {e}")
        return None

# -----------------------------------
# Initialize DB
# -----------------------------------
if LANGCHAIN_AVAILABLE:
    try:
        vectorstore = initialize_chroma_db()
        if vectorstore:
            logger.info("Chroma DB initialized successfully.")
        else:
            logger.warning("Chroma DB initialization failed.")
    except Exception as e:
        logger.exception("Error initializing Chroma DB: %s", e)
else:
    logger.warning("LangChain not available — running in limited mode.")

if vectorstore and retriever is None and LANGCHAIN_AVAILABLE:
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# -----------------------------------
# Prompt Template
# -----------------------------------
def create_prompt(context, question):
    return f"""
You are a GST and tax assistant.
Use the provided context to answer the question accurately.
If no answer is found, reply from general tax knowledge.

Context:
{context}

Question:
{question}

Answer:
"""

# -----------------------------------
# OpenRouter Chat API (LLM)
# -----------------------------------
def call_openrouter_chat(prompt_text):
    if not OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY not found in environment.")

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }
    data = {
        "model": OPENROUTER_MODEL,
        "messages": [{"role": "user", "content": prompt_text}]
    }
    resp = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=data, timeout=REQUEST_TIMEOUT)
    if not resp.ok:
        raise RuntimeError(f"OpenRouter error {resp.status_code}: {resp.text}")
    return resp.json()["choices"][0]["message"]["content"]

# -----------------------------------
# Routes
# -----------------------------------
@app.route("/")
def home():
    try:
        return render_template("index.html")
    except:
        return "<h1>Tax Assistant</h1><p>Backend Running (No Torch).</p>"

@app.route("/query", methods=["POST"])
def query():
    global retriever, vectorstore
    data = request.get_json(force=True)
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "question is required"}), 400

    if not retriever:
        return jsonify({"error": "Vectorstore not initialized"}), 500

    docs = retriever.get_relevant_documents(question)
    results = []
    for doc in docs:
        meta = getattr(doc, "metadata", {})
        results.append({
            "content": doc.page_content,
            "source": meta.get("source"),
            "chunk_index": meta.get("chunk_index")
        })
    return jsonify({"question": question, "chunks": results}), 200

@app.route("/chat", methods=["POST"])
def chat():
    global retriever
    data = request.get_json(force=True)
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "question is required"}), 400

    context = ""
    if retriever:
        docs = retriever.get_relevant_documents(question)
        context = "\n".join([doc.page_content for doc in docs])

    prompt_text = create_prompt(context, question)
    reply = call_openrouter_chat(prompt_text)

    return jsonify({
        "question": question,
        "reply": reply,
        "vectorstore_available": retriever is not None
    })

@app.route("/health")
def health():
    return jsonify({
        "status": "healthy" if vectorstore else "degraded",
        "langchain_available": LANGCHAIN_AVAILABLE,
        "vectorstore_initialized": vectorstore is not None
    })

# -----------------------------------
# Run Flask
# -----------------------------------
if __name__ == "__main__":
    try:
        port = int(os.getenv("PORT", "5000"))
        logger.info(f"Starting Flask app (No Torch) on port {port}...")
        app.run(debug=False, host="0.0.0.0", port=port)
    finally:
        cleanup_chroma_db()


# change the functions

"""
def sentence_chunk(text):
    if not text or not text.strip():
        return []
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]

def paragraph_chunk(text):
    if not text or not text.strip():
        return []
    paragraphs = re.split(r'\n\s*\n+', text)
    return [p.strip() for p in paragraphs if p.strip()]

def hybrid_chunk(text):
    paragraphs = paragraph_chunk(text)
    hybrid = []
    for p in paragraphs:
        hybrid.extend(sentence_chunk(p))
    # if no paragraphs, fallback to sentence chunk of whole text
    if not hybrid:
        hybrid = sentence_chunk(text)
    return hybrid

"""
