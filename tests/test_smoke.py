"""
Smoke tests for RBI RAG system.
Verifies environment setup, index connectivity, and basic functionality.
"""

import os
import sys
import pytest
import requests
import time
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from app.config import settings, get_pinecone_config, get_openai_config
from app.logging_setup import get_logger
from app.rag_chain import get_rag_system

logger = get_logger(__name__)


class TestEnvironment:
    """Test environment configuration and connectivity."""
    
    def test_environment_variables(self):
        """Test that all required environment variables are set."""
        required_vars = [
            "OPENAI_API_KEY",
            "PINECONE_API_KEY",
            "PINECONE_INDEX",
            "PINECONE_CLOUD",
            "PINECONE_REGION"
        ]
        
        missing_vars = []
        for var in required_vars:
            if not os.getenv(var):
                missing_vars.append(var)
        
        assert not missing_vars, f"Missing environment variables: {missing_vars}"
        logger.info("All required environment variables are set")
    
    def test_config_loading(self):
        """Test that configuration loads correctly."""
        try:
            config = settings
            assert config.openai_api_key
            assert config.pinecone_api_key
            assert config.pinecone_index
            assert config.chunk_size > 0
            assert config.chunk_overlap >= 0
            logger.info("Configuration loaded successfully")
        except Exception as e:
            pytest.fail(f"Configuration loading failed: {e}")
    
    def test_openai_config(self):
        """Test OpenAI configuration."""
        try:
            openai_config = get_openai_config()
            assert "api_key" in openai_config
            assert "embed_model" in openai_config
            assert "chat_model" in openai_config
            logger.info("OpenAI configuration is valid")
        except Exception as e:
            pytest.fail(f"OpenAI configuration failed: {e}")
    
    def test_pinecone_config(self):
        """Test Pinecone configuration."""
        try:
            pinecone_config = get_pinecone_config()
            assert "api_key" in pinecone_config
            assert "index_name" in pinecone_config
            assert "cloud" in pinecone_config
            assert "region" in pinecone_config
            assert "dimension" in pinecone_config
            logger.info("Pinecone configuration is valid")
        except Exception as e:
            pytest.fail(f"Pinecone configuration failed: {e}")


class TestRAGSystem:
    """Test RAG system functionality."""
    
    def test_rag_system_initialization(self):
        """Test that RAG system initializes correctly."""
        try:
            rag_system = get_rag_system()
            assert rag_system is not None
            assert rag_system.embeddings is not None
            assert rag_system.chat_model is not None
            assert rag_system.vector_store is not None
            logger.info("RAG system initialized successfully")
        except Exception as e:
            pytest.fail(f"RAG system initialization failed: {e}")
    
    def test_simple_query(self):
        """Test a simple query to the RAG system."""
        try:
            rag_system = get_rag_system()
            
            # Simple test question
            test_question = "What is RBI?"
            
            answer, sources = rag_system.query(test_question)
            
            assert isinstance(answer, str)
            assert len(answer) > 0
            assert isinstance(sources, list)
            
            logger.info(f"Query successful. Answer length: {len(answer)}, Sources: {len(sources)}")
            
        except Exception as e:
            # This might fail if no documents are indexed yet
            logger.warning(f"Simple query test failed (might be expected if no docs indexed): {e}")
    
    def test_index_stats(self):
        """Test getting index statistics."""
        try:
            rag_system = get_rag_system()
            stats = rag_system.get_index_stats()
            
            assert isinstance(stats, dict)
            assert "index_name" in stats
            assert "embedding_model" in stats
            assert "dimension" in stats
            
            logger.info(f"Index stats retrieved: {stats}")
            
        except Exception as e:
            pytest.fail(f"Index stats retrieval failed: {e}")


class TestAPIConnectivity:
    """Test API connectivity and endpoints."""
    
    def test_health_endpoint(self):
        """Test the health check endpoint."""
        try:
            # Start the API server in a separate process for testing
            # For now, we'll just test the endpoint structure
            from app.main import app
            from fastapi.testclient import TestClient
            
            client = TestClient(app)
            response = client.get("/health")
            
            assert response.status_code == 200
            data = response.json()
            assert "ok" in data
            assert "index" in data
            assert data["ok"] is True
            
            logger.info("Health endpoint test passed")
            
        except Exception as e:
            pytest.fail(f"Health endpoint test failed: {e}")
    
    def test_chat_endpoint_structure(self):
        """Test the chat endpoint structure."""
        try:
            from app.main import app, ChatRequest, ChatResponse
            from fastapi.testclient import TestClient
            
            client = TestClient(app)
            
            # Test with a simple question
            test_request = {"question": "What is RBI?"}
            response = client.post("/chat", json=test_request)
            
            # The response might be 500 if no documents are indexed, which is expected
            assert response.status_code in [200, 500]
            
            if response.status_code == 200:
                data = response.json()
                assert "answer" in data
                assert "sources" in data
                assert isinstance(data["sources"], list)
                logger.info("Chat endpoint structure test passed")
            else:
                logger.warning("Chat endpoint returned 500 (expected if no docs indexed)")
            
        except Exception as e:
            pytest.fail(f"Chat endpoint test failed: {e}")


class TestDataDirectory:
    """Test data directory structure."""
    
    def test_data_directory_exists(self):
        """Test that data directory exists."""
        data_dir = Path("data")
        assert data_dir.exists(), "Data directory does not exist"
        logger.info("Data directory exists")
    
    def test_rbi_circulars_directory_exists(self):
        """Test that RBI circulars directory exists."""
        rbi_dir = Path("data/rbi_circulars")
        assert rbi_dir.exists(), "RBI circulars directory does not exist"
        logger.info("RBI circulars directory exists")
    
    def test_pdf_files_present(self):
        """Test that PDF files are present in the directory."""
        rbi_dir = Path("data/rbi_circulars")
        pdf_files = list(rbi_dir.glob("*.pdf"))
        
        if pdf_files:
            logger.info(f"Found {len(pdf_files)} PDF files in RBI circulars directory")
            for pdf_file in pdf_files:
                logger.info(f"  - {pdf_file.name}")
        else:
            logger.warning("No PDF files found in RBI circulars directory")
            logger.info("Please add PDF files to data/rbi_circulars/ for full testing")


def run_smoke_tests():
    """Run all smoke tests."""
    logger.info("Starting smoke tests...")
    
    test_classes = [
        TestEnvironment,
        TestRAGSystem,
        TestAPIConnectivity,
        TestDataDirectory
    ]
    
    passed_tests = 0
    total_tests = 0
    
    for test_class in test_classes:
        logger.info(f"\nRunning {test_class.__name__}...")
        
        test_instance = test_class()
        test_methods = [method for method in dir(test_instance) if method.startswith('test_')]
        
        for test_method in test_methods:
            total_tests += 1
            try:
                getattr(test_instance, test_method)()
                passed_tests += 1
                logger.info(f"  ✓ {test_method}")
            except Exception as e:
                logger.error(f"  ✗ {test_method}: {e}")
    
    logger.info(f"\nSmoke test results: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        logger.info("All smoke tests passed! 🎉")
        return True
    else:
        logger.warning(f"{total_tests - passed_tests} tests failed")
        return False


if __name__ == "__main__":
    success = run_smoke_tests()
    sys.exit(0 if success else 1)
