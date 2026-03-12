__import__("pysqlite3")
import sys
sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_community.document_compressors import FlashrankRerank
from flashrank import Ranker
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# ====================== 1. VECTOR STORE PERSISTENCE LOGIC ======================
PERSIST_DIRECTORY = "./chroma_db_v2"

embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Check if vector store already exists
if os.path.exists(PERSIST_DIRECTORY) and len(os.listdir(PERSIST_DIRECTORY)) > 0:
    print("Loading existing vector store (fast mode)...")
    vectorstore = Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embeddings
    )
else:
    print("First time: Creating and saving vector store...")
    # === Your original loading & chunking code (runs only once) ===
    loader = PyMuPDFLoader("data/harrypotter_1.pdf")
    docs = loader.load()

    def clean_text(text):
        import re
        text = re.sub(r'\n+', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    for doc in docs:
        doc.page_content = clean_text(doc.page_content)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=550,
        chunk_overlap=100,
        separators=["\n\n\n","\n\n", "\n", ". ", " ", ""],
        keep_separator=True
    )
    chunks = splitter.split_documents(docs)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIRECTORY   # ← This saves it to disk
    )
    print(f"Vector store created and saved with {len(chunks)} chunks")

# ====================== 2. LOCAL PHI-3 MINI SETUP ======================
llm = ChatOllama(
    model="phi3:mini",
    temperature=0.0,
    num_ctx=4096,
    num_predict=512,
)

# ====================== 3. RETRIEVER (Flashrank stays the same) ======================
ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir="./flashrank_cache")
compressor = FlashrankRerank(client=ranker, top_n=5)

base_retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 15, "fetch_k": 30}
)

retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever
)

# ====================== 4. PHI-3 OPTIMIZED PROMPT & CHAIN ======================
prompt_template = """<|system|>
You are a precise question-answering assistant. 
Answer using ONLY the context below. Be precise and short.
If the exact information is not present, say "I don't know".

<|user|>
Context:
{context}

Question: {question}

<|assistant|>
"""

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | ChatPromptTemplate.from_template(prompt_template)
    | llm
    | StrOutputParser()
)

# ====================== 5. QUERY LOOP (now super fast) ======================
print("\n=== PDF-QA Agent with LOCAL Phi-3 + Persistent DB Ready ===\n")
while True:
    query = input("Query (or 'q' to quit): ")
    if query.lower() == "q":
        break

    print("\n--- Answering with local Phi-3... ---")
    retriever_docs = retriever.invoke(query)
    for i, doc in enumerate(retriever_docs):
        print(f"Chunk {i+1} (score high): {doc.page_content}...")
    answer = rag_chain.invoke(query)
    print("Answer:", answer)