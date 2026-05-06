import streamlit as st
from typing import TypedDict, List
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.schema import Document
from langchain_core.messages import HumanMessage

from langgraph.graph import StateGraph, END

load_dotenv()


# Page config
st.set_page_config(
    page_title="Medical Device AI",
    page_icon="🏥",
    layout="centered"
)

st.title("🏥 Medical Device AI Assistant")
st.caption("Powered by LangGraph + ChromaDB + OpenAI + Tavily")


class AgentState(TypedDict):
    question: str
    documents: List[Document]
    web_results: str
    answer: str
    source: str


@st.cache_resource
def setup_agent():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings,
        collection_name="medical_devices"
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    web_search = TavilySearchResults(max_results=3)

    def retrieve_from_chroma(state):
        docs = retriever.invoke(state["question"])
        return {"documents": docs, "source": "chroma"}

    def grade_documents(state):
        docs_text = "\n\n".join([d.page_content for d in state["documents"]])
        prompt = f"Question: {state['question']}\n\nDocuments: {docs_text[:1500]}\n\nAre these documents relevant? Reply only yes or no."
        response = llm.invoke([HumanMessage(content=prompt)])
        if "yes" in response.content.strip().lower():
            return "generate_answer"
        return "web_search"

    def search_web(state):
        results = web_search.invoke({"query": state["question"]})
        web_text = "\n\n".join([r["content"] for r in results])
        return {"web_results": web_text, "source": "web"}

    def generate_answer(state):
        if state.get("source") == "web":
            context = state.get("web_results", "")
            note = "🌐 Source: Web Search"
        else:
            context = "\n\n".join([d.page_content for d in state["documents"]])
            note = "📚 Source: Medical Device Database"

        prompt = f"You are a helpful medical device expert. Use the context below to answer the question clearly.\n\nContext: {context}\n\nQuestion: {state['question']}\n\nAnswer:"
        response = llm.invoke([HumanMessage(content=prompt)])
        return {"answer": f"{response.content}\n\n*{note}*"}

    workflow = StateGraph(AgentState)
    workflow.add_node("retrieve", retrieve_from_chroma)
    workflow.add_node("web_search", search_web)
    workflow.add_node("generate_answer", generate_answer)
    workflow.set_entry_point("retrieve")
    workflow.add_conditional_edges("retrieve", grade_documents, {
        "generate_answer": "generate_answer",
        "web_search": "web_search",
    })
    workflow.add_edge("web_search", "generate_answer")
    workflow.add_edge("generate_answer", END)

    return workflow.compile()


# Setup agent (cached)
with st.spinner("Loading AI agent..."):
    agent = setup_agent()


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# Chat input
if prompt := st.chat_input("Ask about medical devices..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get agent response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = agent.invoke({"question": prompt})
            answer = result["answer"]
            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})


# Sidebar info
with st.sidebar:
    st.header("ℹ️ About")
    st.write("""
    This is an *Agentic RAG* chatbot built with:
    - 🧠 LangGraph (agent orchestration)
    - 📦 ChromaDB (2,694 medical devices)
    - 🤖 OpenAI GPT-4o-mini
    - 🌐 Tavily (web search fallback)
    """)

    st.header("💡 Try asking:")
    st.write("- Insulin pumps for elderly")
    st.write("- Class I devices by Danaher")
    st.write("- Latest FDA ventilator approvals")

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()