import os

from flashrank import Ranker
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_classic.retrievers import ParentDocumentRetriever, EnsembleRetriever, ContextualCompressionRetriever
from langchain_classic.storage import LocalFileStore
from langchain_community.document_compressors import FlashrankRerank
from langchain_community.retrievers import BM25Retriever
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import MessagesPlaceholder, ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.stores import InMemoryStore
from langchain_groq import ChatGroq


__import__("pysqlite3")
import sys
sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
load_dotenv()


api_key = os.getenv("GROQ_API_KEY")

# ====================== 1. VECTOR STORE PERSISTENCE LOGIC ======================
PERSIST_DIRECTORY = "./chroma_harry_potter_db_v4"
chat_history = []
# store = InMemoryStore()

# Load PDF
loader = PyMuPDFLoader("harrypotter_1.pdf")
document = loader.load()

# # remove empty docs
# document = [doc for doc in document if doc.page_content.strip()]


def clean_text(text):
    import re
    text = re.sub(r'\n+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# clean documents
for doc in document:
    doc.page_content = clean_text(doc.page_content)

# print("document loaded: \n", document, "\n")
print(f"Loaded {len(document)} pages")
print("document loaded")
parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=150
)

child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma(
    collection_name="HarryPotter",
    embedding_function=embeddings,
    persist_directory=PERSIST_DIRECTORY,
)

store = InMemoryStore()

parent_retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)

if vectorstore._collection.count() == 0:
    print("Creating vector database...")
    parent_retriever.add_documents(document)
else:
    print("Vector DB already exists. Skipping embedding.")

child_docs = child_splitter.split_documents(document)

bm25_retriever = BM25Retriever.from_documents(child_docs)
bm25_retriever.k = 10

hybrid_retriever = EnsembleRetriever(
    retrievers=[parent_retriever, bm25_retriever],
    weights=[0.7, 0.3]
)

ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir="./flashrank_cache")
compressor = FlashrankRerank(client=ranker, top_n=5)

retriever = ContextualCompressionRetriever(
    base_retriever=hybrid_retriever,
    base_compressor=compressor
)

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.0
)

contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Given the chat history and the latest user question, "
     "rewrite the question so it can be understood without the chat history. "
     "Do NOT answer the question."),

    MessagesPlaceholder(variable_name="chat_history"),

    ("human", "{input}")
])

history_aware_retriever = create_history_aware_retriever(
    llm,
    retriever,
    contextualize_q_prompt
)

# ========================== 5. STRONG GROUNDED PROMPT ==========================
prompt_template = """
You are a precise PDF reader  expert. 
Answer the question using ONLY the provided context. 
If the answer is not in the context, reply exactly: "I don't know."

Context:
{context}

Question: {question}
Answer:
"""

prompt = ChatPromptTemplate.from_template(prompt_template)

# ========================== 6. FINAL RAG CHAIN (Modern LangChain style) ==========================
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

chain = (
    {"context": history_aware_retriever | format_docs,"question": RunnablePassthrough()}
    | ChatPromptTemplate.from_template(prompt_template)
    | llm
    | StrOutputParser()
)

print("Parent docs:", len(document))

# child_docs = child_splitter.split_documents(document)
print("Child docs:", len(child_docs))

print("Vector DB count:", vectorstore._collection.count())
# ========================== 7. RUN LOOP WITH SOURCE DEBUG ==========================
print("\n=== Harry Potter QA Agent Ready (Improved Version) ===\n")
while True:
    query = input("Query (or 'q' to quit): ")
    if query.lower() == "q":
        break

    print("\n--- Retrieved & Reranked Chunks ---")
    docs = retriever.invoke(query)

    for i, doc in enumerate(docs):
        print(f"\nParent Doc {i + 1}")
        print(doc.page_content[:500])

    print("\n--- LLM Answer ---")
    response = chain.invoke({
        "input": query,
        "chat_history": chat_history
    })
    print(f"Answer: {response}")
    chat_history.append(HumanMessage(content=query))
    chat_history.append(AIMessage(content=response))