import os
from typing import TypedDict, List
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.schema import Document
from langchain_core.messages import HumanMessage

from langgraph.graph import StateGraph, END

load_dotenv()


class AgentState(TypedDict):
    question: str
    documents: List[Document]
    web_results: str
    answer: str
    source: str


print("Setting up tools...")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings,
    collection_name="medical_devices"
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
web_search = TavilySearchResults(max_results=3)

print("Tools ready!")


def retrieve_from_chroma(state):
    print("Searching medical device database...")
    question = state["question"]
    docs = retriever.invoke(question)
    return {"documents": docs, "source": "chroma"}


def grade_documents(state):
    print("Checking if results are relevant...")
    question = state["question"]
    docs = state["documents"]
    docs_text = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"Question: {question}\n\nDocuments: {docs_text[:1500]}\n\nAre the documents relevant to the question? Reply only yes or no."
    response = llm.invoke([HumanMessage(content=prompt)])
    grade = response.content.strip().lower()
    print(f"Grade: {grade}")

    if "yes" in grade:
        return "generate_answer"
    else:
        return "web_search"


def search_web(state):
    print("Searching the web with Tavily...")
    question = state["question"]
    results = web_search.invoke({"query": question})
    web_text = "\n\n".join([r["content"] for r in results])
    return {"web_results": web_text, "source": "web"}


def generate_answer(state):
    print("Writing answer...")
    question = state["question"]

    if state.get("source") == "web":
        context = state.get("web_results", "")
        source_note = "(Source: Web Search)"
    else:
        docs = state["documents"]
        context = "\n\n".join([doc.page_content for doc in docs])
        source_note = "(Source: Medical Device Database)"

    prompt = f"You are a helpful medical device expert. Use the context below to answer the question clearly and concisely.\n\nContext: {context}\n\nQuestion: {question}\n\nAnswer:"
    response = llm.invoke([HumanMessage(content=prompt)])
    answer = f"{response.content}\n\n{source_note}"
    return {"answer": answer}


print("Building agent graph...")

workflow = StateGraph(AgentState)
workflow.add_node("retrieve", retrieve_from_chroma)
workflow.add_node("web_search", search_web)
workflow.add_node("generate_answer", generate_answer)

workflow.set_entry_point("retrieve")
workflow.add_conditional_edges(
    "retrieve",
    grade_documents,
    {
        "generate_answer": "generate_answer",
        "web_search": "web_search",
    }
)
workflow.add_edge("web_search", "generate_answer")
workflow.add_edge("generate_answer", END)

agent = workflow.compile()
print("Agent ready!\n")

print("=" * 60)
print("MEDICAL DEVICE AGENTIC RAG")
print("=" * 60)
print("Ask me anything about medical devices!")
print("Type 'quit' to exit.\n")

while True:
    question = input("Your question: ").strip()

    if question.lower() in ["quit", "exit", "bye"]:
        print("Bye bro!")
        break

    if not question:
        continue

    print("\n" + "=" * 60)
    result = agent.invoke({"question": question})
    print("\n" + "=" * 60)
    print("ANSWER:\n")
    print(result["answer"])
    print("=" * 60 + "\n")