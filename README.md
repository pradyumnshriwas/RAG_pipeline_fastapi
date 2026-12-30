# PDF RAG API

A small Retrieval-Augmented Generation (RAG) API built with FastAPI. It loads a
PDF, splits its text into chunks, embeds the chunks locally, and uses Google
Gemini to answer questions using the retrieved context.

## Live deployments

- [RAG app v1.1](https://rag-app-v1-1.onrender.com)
- [RAG app v1](https://rag-app-v1.onrender.com)

## Requirements

- Python 3.13 or newer
- A Google AI API key for Gemini

## Setup

Clone the repository and install the dependencies. With [uv](https://docs.astral.sh/uv/):

bash
uv sync


Alternatively, use pip:

bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt


Create a .env file in the project root and add your Google AI API key:

dotenv
GOOGLE_API_KEY=your_api_key


The service uses data/sample.pdf by default. Replace that file with the PDF
you want to query, keeping the same path, before starting the application.

## Run

Start the development server from the project root:

bash
uvicorn main:app --reload


On startup, the application reads and chunks the PDF, creates local embeddings,
and builds an in-memory vector store. The embedding model is
sentence-transformers/all-MiniLM-L6-v2. The vector store is rebuilt whenever
the application starts; it is not persisted between runs.

Interactive API documentation is available at <http://127.0.0.1:8000/docs>.

## Ask a question

Send a POST request to /ask with a JSON body containing a query of at
least three characters:

bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query":"What is this document about?"}'


The response contains a status and the generated answer:

json
{
  "status": "200",
  "result": "The answer based on the PDF contents."
}