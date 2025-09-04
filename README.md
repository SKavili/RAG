# RBI Compliance RAG System

A comprehensive Retrieval-Augmented Generation (RAG) system for RBI compliance circulars. This system ingests PDF documents, creates embeddings, stores them in Pinecone, and provides a chat API for querying RBI compliance information with proper citations.

## Features

- **PDF Processing**: Automatically processes RBI circular PDFs from local directory
- **Intelligent Chunking**: Uses RecursiveCharacterTextSplitter with configurable chunk size and overlap
- **OpenAI Embeddings**: Leverages text-embedding-3-large for high-quality vector representations
- **Pinecone Storage**: Serverless vector database for scalable similarity search
- **MMR Retrieval**: Maximum Marginal Relevance for diverse and relevant document retrieval
- **FastAPI Backend**: RESTful API with automatic documentation
- **Citation Support**: Provides exact source citations with file names and page numbers
- **Defensive Coding**: Retry mechanisms, comprehensive error handling, and structured logging
- **IST Timezone**: All logging timestamps in Asia/Kolkata timezone

## Tech Stack

- **Python 3.10+**
- **LangChain**: Modern modular imports for document processing and chains
- **OpenAI**: Embeddings and chat completions
- **Pinecone**: Serverless vector database
- **FastAPI**: Web API framework
- **Pydantic**: Data validation and settings management
- **Tenacity**: Retry mechanisms for robust API calls

## Project Structure

```
RAG/
├── app/
│   ├── __init__.py
│   ├── config.py              # Environment configuration and validation
│   ├── logging_setup.py       # Structured logging with IST timezone
│   ├── rag_chain.py          # RAG system implementation
│   └── main.py               # FastAPI application
├── scripts/
│   └── ingest.py             # PDF ingestion and indexing script
├── tests/
│   └── test_smoke.py         # Smoke tests for system verification
├── data/
│   └── rbi_circulars/        # Directory for RBI PDF files
├── requirements.txt          # Python dependencies
├── env.example              # Environment variables template
└── README.md               # This file
```

## Setup Instructions

### 1. Environment Setup

Create a virtual environment and install dependencies:

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Environment Configuration

Copy the environment template and configure your API keys:

```bash
cp env.example .env
```

Edit `.env` file with your actual API keys:

```env
# OpenAI Configuration
OPENAI_API_KEY=sk-your-openai-api-key-here
OPENAI_EMBED_MODEL=text-embedding-3-large
OPENAI_CHAT_MODEL=gpt-4o-mini

# Pinecone Configuration
PINECONE_API_KEY=pcn-your-pinecone-api-key-here
PINECONE_INDEX=rbi-circulars
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1

# Chunking Configuration
CHUNK_SIZE=1200
CHUNK_OVERLAP=200

# Logging Configuration
LOG_LEVEL=INFO
```

### 3. Add RBI PDF Files

Place your RBI compliance circular PDFs in the `data/rbi_circulars/` directory:

```bash
# Create directory if it doesn't exist
mkdir -p data/rbi_circulars

# Copy your PDF files
cp /path/to/your/rbi/circulars/*.pdf data/rbi_circulars/
```

### 4. Ingest Documents

Run the ingestion script to process PDFs and create embeddings:

```bash
python scripts/ingest.py
```

This will:
- Load all PDF files from `data/rbi_circulars/`
- Extract text and metadata
- Split documents into chunks
- Create embeddings using OpenAI
- Create Pinecone index if it doesn't exist
- Store vectors in Pinecone

### 5. Start the API Server

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

The API will be available at `http://127.0.0.1:8000`

## API Usage

### Health Check

```bash
curl http://127.0.0.1:8000/health
```

Response:
```json
{
  "ok": true,
  "index": "rbi-circulars"
}
```

### Chat Endpoint

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"What does the RBI circular on XYZ require for KYC compliance?"}'
```

Response:
```json
{
  "answer": "According to the RBI circular on XYZ, KYC compliance requires...",
  "sources": [
    {
      "file_name": "rbi_circular_xyz.pdf",
      "title": "RBI Circular on XYZ Guidelines",
      "page": "3",
      "chunk_id": "abc123...",
      "score": 0.87
    }
  ]
}
```

### API Documentation

Visit `http://127.0.0.1:8000/docs` for interactive API documentation.

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key | Required |
| `OPENAI_EMBED_MODEL` | Embedding model | `text-embedding-3-large` |
| `OPENAI_CHAT_MODEL` | Chat model | `gpt-4o-mini` |
| `PINECONE_API_KEY` | Pinecone API key | Required |
| `PINECONE_INDEX` | Pinecone index name | `rbi-circulars` |
| `PINECONE_CLOUD` | Pinecone cloud provider | `aws` |
| `PINECONE_REGION` | Pinecone region | `us-east-1` |
| `CHUNK_SIZE` | Document chunk size | `1200` |
| `CHUNK_OVERLAP` | Chunk overlap size | `200` |
| `LOG_LEVEL` | Logging level | `INFO` |

### Embedding Model Dimensions

The system automatically configures Pinecone index dimensions based on the embedding model:

- `text-embedding-3-small`: 1536 dimensions
- `text-embedding-3-large`: 3072 dimensions
- `text-embedding-ada-002`: 1536 dimensions

## Testing

Run smoke tests to verify system functionality:

```bash
python tests/test_smoke.py
```

The smoke tests verify:
- Environment variable configuration
- Configuration loading
- RAG system initialization
- API endpoint structure
- Data directory setup

## Key Features

### Intelligent Document Processing

- **Metadata Extraction**: Automatically extracts titles from document content
- **Page-level Chunking**: Maintains page references for accurate citations
- **Deduplication**: Uses content hashing to avoid duplicate chunks

### Advanced Retrieval

- **MMR (Maximum Marginal Relevance)**: Balances relevance and diversity
- **Configurable Parameters**: Adjustable k, fetch_k, and lambda_mult values
- **Score-based Ranking**: Returns relevance scores for retrieved documents

### Robust Error Handling

- **Retry Mechanisms**: Automatic retries for API calls with exponential backoff
- **Comprehensive Logging**: Structured logging with IST timezone
- **Graceful Degradation**: Handles missing documents and API failures

### Production Ready

- **Type Hints**: Full type annotation for better code maintainability
- **Pydantic Validation**: Data validation for API requests and responses
- **CORS Support**: Cross-origin resource sharing for web applications
- **Health Checks**: Built-in health monitoring endpoints

## Troubleshooting

### Common Issues

1. **Missing API Keys**: Ensure all required environment variables are set
2. **Pinecone Index Not Found**: The system will create the index automatically
3. **No PDF Files**: Add PDF files to `data/rbi_circulars/` directory
4. **Memory Issues**: Reduce chunk size or process files in batches

### Logs

Check logs for detailed error information. Logs are timestamped in IST timezone and include:
- System initialization
- Document processing progress
- API call status
- Error details with stack traces

## Development

### Adding New Features

1. **New Document Types**: Extend the loader in `scripts/ingest.py`
2. **Custom Retrieval**: Modify retriever parameters in `app/rag_chain.py`
3. **Additional Endpoints**: Add new routes in `app/main.py`

### Code Quality

- Follow PEP 8 style guidelines
- Add type hints to all functions
- Include docstrings for classes and methods
- Write tests for new functionality

## License

This project is licensed under the MIT License.

## Support

For issues and questions:
1. Check the logs for error details
2. Run smoke tests to verify configuration
3. Ensure all dependencies are installed correctly
4. Verify API keys and permissions

## Future Enhancements

- **Streamlit UI**: Web interface for easier interaction
- **Rate Limiting**: API rate limiting with backoff
- **CLI Interface**: Command-line interface for queries
- **Batch Processing**: Support for large document collections
- **Advanced Analytics**: Query analytics and usage statistics
