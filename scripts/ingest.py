"""
PDF ingestion script for RBI compliance circulars.
Processes PDFs, chunks them, creates embeddings, and stores in Pinecone.
"""

import os
import sys
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
from pinecone import Pinecone, ServerlessSpec
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import (
    settings, 
    get_pinecone_config, 
    get_openai_config, 
    get_chunking_config,
    get_embedding_dimension
)
from app.logging_setup import get_logger

logger = get_logger(__name__)


class PDFIngester:
    """PDF ingestion and indexing system."""
    
    def __init__(self):
        """Initialize the ingester with configuration."""
        self.pinecone_config = get_pinecone_config()
        self.openai_config = get_openai_config()
        self.chunking_config = get_chunking_config()
        
        # Initialize embeddings
        self.embeddings = OpenAIEmbeddings(
            model=self.openai_config["embed_model"],
            openai_api_key=self.openai_config["api_key"]
        )
        
        # Initialize Pinecone client
        self.pc = Pinecone(api_key=self.pinecone_config["api_key"])
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunking_config["chunk_size"],
            chunk_overlap=self.chunking_config["chunk_overlap"],
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        logger.info("PDF ingester initialized")
    
    def _create_index_if_not_exists(self) -> None:
        """Create Pinecone index if it doesn't exist."""
        index_name = self.pinecone_config["index_name"]
        
        try:
            # Check if index exists
            existing_indexes = [index.name for index in self.pc.list_indexes()]
            
            if index_name not in existing_indexes:
                logger.info(f"Creating Pinecone index: {index_name}")
                
                self.pc.create_index(
                    name=index_name,
                    dimension=self.pinecone_config["dimension"],
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud=self.pinecone_config["cloud"],
                        region=self.pinecone_config["region"]
                    )
                )
                
                logger.info(f"Index {index_name} created successfully")
            else:
                logger.info(f"Index {index_name} already exists")
                
        except Exception as e:
            logger.error(f"Error creating index: {e}")
            raise
    
    def _load_pdf(self, file_path: str) -> List[Document]:
        """
        Load PDF file and extract text.
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            List of documents with page content and metadata
        """
        try:
            logger.info(f"Loading PDF: {file_path}")
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            
            # Add file metadata to each document
            file_name = Path(file_path).name
            for i, doc in enumerate(documents):
                doc.metadata.update({
                    "file_name": file_name,
                    "source_path": file_path,
                    "page": i + 1,
                    "title": self._extract_title(doc.page_content, file_name)
                })
            
            logger.info(f"Loaded {len(documents)} pages from {file_name}")
            return documents
            
        except Exception as e:
            logger.error(f"Error loading PDF {file_path}: {e}")
            raise
    
    def _extract_title(self, content: str, file_name: str) -> str:
        """
        Extract title from document content or use filename.
        
        Args:
            content: Document content
            file_name: Name of the file
            
        Returns:
            Extracted or derived title
        """
        # Try to extract title from first few lines
        lines = content.split('\n')[:5]
        for line in lines:
            line = line.strip()
            if line and len(line) > 10 and len(line) < 200:
                # Remove common prefixes
                if line.startswith(('RBI/', 'Reserve Bank of India', 'Circular')):
                    return line
                # Check if it looks like a title
                if any(word in line.lower() for word in ['circular', 'guidelines', 'instructions']):
                    return line
        
        # Fallback to filename without extension
        return Path(file_name).stem.replace('_', ' ').title()
    
    def _create_chunk_id(self, file_name: str, page: int, chunk_start: int) -> str:
        """
        Create unique chunk ID for deduplication.
        
        Args:
            file_name: Name of the file
            page: Page number
            chunk_start: Starting position of chunk
            
        Returns:
            Unique chunk identifier
        """
        content = f"{file_name}_{page}_{chunk_start}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def _process_documents(self, documents: List[Document]) -> List[Document]:
        """
        Process documents by chunking and adding metadata.
        
        Args:
            documents: List of documents to process
            
        Returns:
            List of processed chunks
        """
        all_chunks = []
        
        for doc in documents:
            # Split document into chunks
            chunks = self.text_splitter.split_documents([doc])
            
            # Add chunk metadata
            for i, chunk in enumerate(chunks):
                chunk_id = self._create_chunk_id(
                    doc.metadata["file_name"],
                    doc.metadata["page"],
                    i
                )
                
                chunk.metadata.update({
                    "chunk_id": chunk_id,
                    "chunk_index": i,
                    "total_chunks": len(chunks)
                })
                
                all_chunks.append(chunk)
        
        logger.info(f"Created {len(all_chunks)} chunks from {len(documents)} documents")
        return all_chunks
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10)
    )
    def _upsert_to_pinecone(self, chunks: List[Document]) -> None:
        """
        Upsert chunks to Pinecone vector store.
        
        Args:
            chunks: List of document chunks to upsert
        """
        try:
            logger.info(f"Upserting {len(chunks)} chunks to Pinecone...")
            
            # Create vector store
            vector_store = PineconeVectorStore(
                index_name=self.pinecone_config["index_name"],
                embedding=self.embeddings,
                pinecone_api_key=self.pinecone_config["api_key"]
            )
            
            # Upsert documents
            vector_store.add_documents(chunks)
            
            logger.info("Successfully upserted chunks to Pinecone")
            
        except Exception as e:
            logger.error(f"Error upserting to Pinecone: {e}")
            raise
    
    def ingest_pdfs(self, pdf_directory: str) -> Dict[str, Any]:
        """
        Ingest all PDFs from a directory.
        
        Args:
            pdf_directory: Path to directory containing PDFs
            
        Returns:
            Dictionary with ingestion statistics
        """
        pdf_dir = Path(pdf_directory)
        if not pdf_dir.exists():
            raise ValueError(f"PDF directory does not exist: {pdf_directory}")
        
        # Create index if needed
        self._create_index_if_not_exists()
        
        # Find all PDF files
        pdf_files = list(pdf_dir.glob("*.pdf"))
        if not pdf_files:
            logger.warning(f"No PDF files found in {pdf_directory}")
            return {"files_processed": 0, "chunks_created": 0}
        
        logger.info(f"Found {len(pdf_files)} PDF files to process")
        
        all_documents = []
        processed_files = []
        
        # Process each PDF
        for pdf_file in pdf_files:
            try:
                documents = self._load_pdf(str(pdf_file))
                all_documents.extend(documents)
                processed_files.append(pdf_file.name)
                logger.info(f"Processed: {pdf_file.name}")
            except Exception as e:
                logger.error(f"Failed to process {pdf_file.name}: {e}")
                continue
        
        if not all_documents:
            logger.warning("No documents were successfully processed")
            return {"files_processed": 0, "chunks_created": 0}
        
        # Process documents into chunks
        chunks = self._process_documents(all_documents)
        
        # Upsert to Pinecone
        self._upsert_to_pinecone(chunks)
        
        # Get index stats
        index_stats = self._get_index_stats()
        
        return {
            "files_processed": len(processed_files),
            "documents_processed": len(all_documents),
            "chunks_created": len(chunks),
            "processed_files": processed_files,
            "index_stats": index_stats
        }
    
    def _get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the Pinecone index."""
        try:
            index = self.pc.Index(self.pinecone_config["index_name"])
            stats = index.describe_index_stats()
            return {
                "total_vector_count": stats.total_vector_count,
                "dimension": stats.dimension,
                "index_fullness": stats.index_fullness
            }
        except Exception as e:
            logger.error(f"Error getting index stats: {e}")
            return {"error": str(e)}


def main():
    """Main function to run the ingestion process."""
    try:
        logger.info("Starting PDF ingestion process...")
        
        # Initialize ingester
        ingester = PDFIngester()
        
        # Get PDF directory from settings
        pdf_directory = settings.rbi_circulars_dir
        
        # Run ingestion
        results = ingester.ingest_pdfs(pdf_directory)
        
        # Print summary
        print("\n" + "="*50)
        print("INGESTION SUMMARY")
        print("="*50)
        print(f"Files processed: {results['files_processed']}")
        print(f"Documents processed: {results['documents_processed']}")
        print(f"Chunks created: {results['chunks_created']}")
        print(f"Index: {settings.pinecone_index}")
        
        if "index_stats" in results and "error" not in results["index_stats"]:
            stats = results["index_stats"]
            print(f"Total vectors in index: {stats.get('total_vector_count', 'Unknown')}")
            print(f"Index dimension: {stats.get('dimension', 'Unknown')}")
        
        print("\nProcessed files:")
        for file_name in results.get("processed_files", []):
            print(f"  - {file_name}")
        
        print("="*50)
        logger.info("PDF ingestion completed successfully")
        
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
