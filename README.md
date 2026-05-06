# 🏥 Agentic RAG Pipeline with LangGraph + ChromaDB

A production-ready Agentic RAG chatbot that answers medical device questions using vector search and intelligent web fallback.

## 🎯 Features

- 🧠 LangGraph Agent for smart routing
- 📦 ChromaDB Vector Store with 2,694 medical devices
- 🤖 OpenAI GPT-4o-mini for natural language
- 🌐 Tavily Web Search fallback
- 🎨 Streamlit UI

## 🛠️ Tech Stack

- LangGraph (agent orchestration)
- ChromaDB (vector database)
- OpenAI (embeddings + LLM)
- Tavily (web search)
- Streamlit (UI)

## 🚀 Setup

1. Clone the repo
2. Create venv: python3 -m venv venv && source venv/bin/activate
3. Install: pip install -r requirements.txt
4. Add .env with API keys
5. Run: python ingest.py then streamlit run streamlit_app.py

## 📊 How It Works

User Question → Search ChromaDB → Grade results → If good: Answer / If not: Search Web → Generate Answer

## 📚 Dataset

Medical Device Manuals from Kaggle (2,694 devices)