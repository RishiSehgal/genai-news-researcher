# 📰 RockyBot — GenAI News Research Tool

An AI-powered news research tool for equity analysts. Paste article URLs, ask questions, get sourced answers.

## 🎓 100% FREE Setup

### Prerequisites
- Python 3.9+ installed ([download here](https://python.org))
- A Google account (for free Gemini API key)

### Step 1: Get Your FREE Gemini API Key
1. Go to [https://aistudio.google.com/apikey](https://aistudio.google.com/apikey)
2. Sign in with your Google account
3. Click **"Create API Key"**
4. Copy the key

### Step 2: Clone & Setup
```bash
# Clone the project (or download and unzip)
git clone <your-repo-url>
cd rockybot

# Install dependencies
pip install -r requirements.txt

# Create .env file and paste your key
echo "GOOGLE_API_KEY=paste_your_key_here" > .env
```

### Step 3: Run
```bash
streamlit run main.py
```

The app opens at `http://localhost:8501`

## 🏗️ Architecture

```
User Input (URLs)
      ↓
[Document Loader] → Fetches HTML, extracts article text
      ↓
[Text Splitter] → Breaks into 1000-char chunks with 200-char overlap
      ↓
[Embeddings] → HuggingFace all-MiniLM-L6-v2 (runs locally, FREE)
      ↓
[FAISS Index] → Stores vectors for fast semantic search
      ↓
User asks a question
      ↓
[Retriever] → Finds top 4 most relevant chunks
      ↓
[Gemini LLM] → Generates answer from chunks (FREE API)
      ↓
Answer + Source Citations displayed in chat
```

## 💰 Cost: $0
- Python: Free
- Streamlit: Free
- LangChain: Free (open source)
- FAISS: Free (open source, runs locally)
- HuggingFace Embeddings: Free (runs locally)
- Google Gemini API: Free tier (15 req/min)

## 📁 Project Structure
```
rockybot/
├── main.py              # Streamlit UI + app logic
├── requirements.txt     # Dependencies
├── .env                 # Your Gemini API key
├── utils/
│   ├── loader.py        # URL fetching & text extraction
│   ├── splitter.py      # Text chunking
│   ├── embeddings.py    # HuggingFace local embeddings
│   ├── vectorstore.py   # FAISS index management
│   └── qa_chain.py      # LangChain QA with Gemini
└── faiss_store/         # Auto-generated index files
```

## 🚀 Free Deployment on Streamlit Cloud
1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Add `GOOGLE_API_KEY` in the app's Secrets settings
5. Deploy — your app is live for free!
