# Importing all the required modules
from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

# Load environment variables, basically external APIs
load_dotenv()

# Create FastAPI object
app = FastAPI(
    title="rag_application",
    description="load data from a pdf and have llm generate output based on that data from pdf, simply basic pdf rag pipeline using fastapi."
)

# pydantic classes for validation
class QueryRequest(BaseModel):
    query: str = Field(...,description="User query.", min_length=3)

class AnswerResponse(BaseModel):
    status: str
    result: str

# Loading PDF as python list of Document
PDF_PATH="data/sample.pdf"
loader = PyPDFLoader(PDF_PATH)
docs = loader.load()

# Splitting the Document in chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(docs)

# Embedding models
embeddings = HuggingFaceEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2"
)

# Creating vector store using embedding model and document chunks
vector_store = InMemoryVectorStore.from_documents(
    embedding=embeddings,
    documents=chunks
)

# Creating retriever using the vector_store
retriever = vector_store.as_retriever(
    search_tpye="similarity",
    search_kwargs={"k": 2}
)

# Creating Model client
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

# Creating parser
parser = StrOutputParser()

# Formating the document objects so that the prompt get the content only and not metadata
def format_docs(documents):
    return "\n\n".join(doc.page_content for doc in documents)

# Creating the prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "you have to generate the response based on the context given only."),
    ("human", "context: {context}\n question: {question}")
])

# Creating chain
chain = {"question": RunnablePassthrough(), "context": retriever | format_docs} | prompt | model | parser

# # Trial run
# query = input("question: ")

# response = chain.invoke(query)

# print(response)

@app.post("/ask", response_model=AnswerResponse)
def ask_question(req: QueryRequest):
    answer = chain.invoke(req.query)
    return AnswerResponse(status="200", result=answer)

