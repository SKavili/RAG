"""
RAG chain implementation for RBI compliance circulars.
Builds Pinecone retriever with MMR and LCEL chain for question answering.
"""

from typing import List, Dict, Any, Tuple
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from tenacity import retry, stop_after_attempt, wait_exponential
import hashlib

from app.config import get_pinecone_config, get_openai_config
from app.logging_setup import get_logger

logger = get_logger(__name__)


class RBIComplianceRAG:
    """RAG system for RBI compliance circulars."""
    
    def __init__(self):
        """Initialize the RAG system with Pinecone and OpenAI."""
        self.pinecone_config = get_pinecone_config()
        self.openai_config = get_openai_config()
        
        # Initialize embeddings
        self.embeddings = OpenAIEmbeddings(
            model=self.openai_config["embed_model"],
            openai_api_key=self.openai_config["api_key"]
        )
        
        # Initialize chat model
        self.chat_model = ChatOpenAI(
            model=self.openai_config["chat_model"],
            openai_api_key=self.openai_config["api_key"],
            temperature=0.1
        )
        
        # Initialize vector store
        self.vector_store = self._initialize_vector_store()
        
        # Build the RAG chain
        self.rag_chain = self._build_rag_chain()
        
        logger.info("RAG system initialized successfully")
    
    def _initialize_vector_store(self) -> PineconeVectorStore:
        """Initialize Pinecone vector store."""
        try:
            vector_store = PineconeVectorStore(
                index_name=self.pinecone_config["index_name"],
                embedding=self.embeddings,
                pinecone_api_key=self.pinecone_config["api_key"]
            )
            logger.info(f"Connected to Pinecone index: {self.pinecone_config['index_name']}")
            return vector_store
        except Exception as e:
            logger.error(f"Failed to initialize Pinecone vector store: {e}")
            raise
    
    def _format_docs(self, docs: List[Document]) -> str:
        """
        Format documents for the prompt.
        
        Args:
            docs: List of retrieved documents
            
        Returns:
            Formatted string with document content and metadata
        """
        formatted_docs = []
        for doc in docs:
            metadata = doc.metadata
            content = doc.page_content
            
            # Extract metadata
            file_name = metadata.get("file_name", "Unknown")
            title = metadata.get("title", "Unknown")
            page = metadata.get("page", "Unknown")
            
            # Format the document
            formatted_doc = f"""Source: {file_name} | Title: {title} | Page: {page}

{content}"""
            formatted_docs.append(formatted_doc)
        
        return "\n\n---\n\n".join(formatted_docs)
    
    def _build_rag_chain(self):
        """Build the RAG chain using LCEL."""
        
        # Create retriever with MMR
        retriever = self.vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 6,
                "fetch_k": 20,
                "lambda_mult": 0.25
            }
        )
        
        # Create prompt template
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", """You are an RBI compliance assistant. Answer using ONLY the provided context from RBI circulars.
- Quote exact lines where relevant.
- Be concise and precise.
- If uncertain or out-of-scope, say you don't know.
- Always include "Sources:" with file name and page numbers."""),
            ("human", """Question: {question}

Context:
{context}""")
        ])
        
        # Build the chain
        rag_chain = (
            RunnableParallel({
                "context": retriever | self._format_docs,
                "question": RunnablePassthrough()
            })
            | prompt_template
            | self.chat_model
            | StrOutputParser()
        )
        
        return rag_chain
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10)
    )
    def query(self, question: str) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Query the RAG system with a question.
        
        Args:
            question: User question about RBI compliance
            
        Returns:
            Tuple of (answer, sources) where sources contains metadata
        """
        try:
            logger.info(f"Processing question: {question[:100]}...")
            
            # Get relevant documents
            retriever = self.vector_store.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": 6,
                    "fetch_k": 20,
                    "lambda_mult": 0.25
                }
            )
            
            docs = retriever.get_relevant_documents(question)
            logger.info(f"Retrieved {len(docs)} relevant documents")
            
            if not docs:
                return "I don't have any relevant information about this topic in the RBI circulars.", []
            
            # Format context
            context = self._format_docs(docs)
            
            # Generate answer
            prompt = ChatPromptTemplate.from_messages([
                ("system", """You are an RBI compliance assistant. Answer using ONLY the provided context from RBI circulars.
- Quote exact lines where relevant.
- Be concise and precise.
- If uncertain or out-of-scope, say you don't know.
- Always include "Sources:" with file name and page numbers."""),
                ("human", f"""Question: {question}

Context:
{context}""")
            ])
            
            chain = prompt | self.chat_model | StrOutputParser()
            answer = chain.invoke({"question": question, "context": context})
            
            # Prepare sources
            sources = self._prepare_sources(docs)
            
            logger.info(f"Generated answer with {len(sources)} sources")
            return answer, sources
            
        except Exception as e:
            logger.error(f"Error processing question: {e}")
            raise
    
    def _prepare_sources(self, docs: List[Document]) -> List[Dict[str, Any]]:
        """
        Prepare sources list from retrieved documents.
        
        Args:
            docs: List of retrieved documents
            
        Returns:
            List of source dictionaries with metadata
        """
        sources = []
        seen_sources = set()
        
        for doc in docs:
            metadata = doc.metadata
            
            # Create unique identifier for deduplication
            source_key = (
                metadata.get("file_name", "unknown"),
                metadata.get("page", "unknown")
            )
            
            if source_key not in seen_sources:
                seen_sources.add(source_key)
                
                source = {
                    "file_name": metadata.get("file_name", "Unknown"),
                    "title": metadata.get("title", "Unknown"),
                    "page": metadata.get("page", "Unknown"),
                    "chunk_id": metadata.get("chunk_id", "Unknown"),
                    "score": metadata.get("score", 0.0)
                }
                sources.append(source)
        
        return sources
    
    def get_index_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the Pinecone index.
        
        Returns:
            Dictionary with index statistics
        """
        try:
            # This would require direct Pinecone client access
            # For now, return basic info
            return {
                "index_name": self.pinecone_config["index_name"],
                "embedding_model": self.openai_config["embed_model"],
                "dimension": self.pinecone_config["dimension"]
            }
        except Exception as e:
            logger.error(f"Error getting index stats: {e}")
            return {"error": str(e)}


# Global RAG instance
rag_system = None


def get_rag_system() -> RBIComplianceRAG:
    """Get or create the global RAG system instance."""
    global rag_system
    if rag_system is None:
        rag_system = RBIComplianceRAG()
    return rag_system
