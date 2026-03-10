__import__("pysqlite3")
import sys

sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
from langchain_community.document_loaders import PyPDFLoader
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

# Load PDF
loader = PyPDFLoader("harrypotter_1.pdf")
document = loader.load()

# remove empty docs
document = [doc for doc in document if doc.page_content.strip()]


def clean_text(text):
    text = re.sub(r'\n+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# clean documents
for doc in document:
    doc.page_content = clean_text(doc.page_content)

# print("document loaded: \n", document, "\n")

print("document loaded")

# Split text
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(document)
print("chunking completed")
# Embeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Vector DB
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings
)

print("vector stores")

# retriever = vectorstore.as_retriever(
#     search_type="mmr",
#     search_kwargs={"k":5}
# )


# LLM
llm = ChatOllama(
    model="phi3:mini",
    temperature=0.3,
    keep_alive=-1
)
chat_history = InMemoryChatMessageHistory()

retriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 3}
    ),
    llm=llm,
    include_original=True
)

while True:
    # Ask question
    query = input("Query: ")

    if query == "quit":
        break

    docs = retriever.invoke(query)

    docs = docs[:3]
    context = "\n".join([doc.page_content for doc in docs])

    prompt = f"""
    You are a question-answering assistant.

    Use ONLY the provided context to answer the question.
    If the answer is not in the context, say "I don't know".
    Answer the question using the context below.

    Context:
    {context}

    Query:
    {query}
    """

    print("the given prompt to llm is: ", prompt)

    response = llm.invoke(prompt)

    print(response.content)
    chat_history.add_user_message(query)
    chat_history.add_ai_message(response.content)