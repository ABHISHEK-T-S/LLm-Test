"""
RAG Retriever Module
Handles document indexing and retrieval using FAISS vector store.
"""

import os
from typing import List, Dict, Any
import yaml
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document


class RAGRetriever:
    """
    Retriever component for RAG system.
    Handles document loading, chunking, embedding, and retrieval.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize retriever with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize embeddings
        embedding_model = self.config['embeddings']['model']
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'}
        )
        
        self.top_k = self.config['vector_store']['top_k']
        self.vector_store = None
        
    def load_documents(self, docs_path: str) -> List[Document]:
        """Load documents from directory."""
        documents = []
        docs_dir = Path(docs_path)
        
        for file_path in docs_dir.glob("*.txt"):
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                doc = Document(
                    page_content=content,
                    metadata={"source": file_path.name}
                )
                documents.append(doc)
        
        return documents
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks."""
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        chunks = text_splitter.split_documents(documents)
        return chunks
    
    def build_index(self, docs_path: str) -> None:
        """Build vector index from documents."""
        print(f"Loading documents from {docs_path}...")
        documents = self.load_documents(docs_path)
        print(f"Loaded {len(documents)} documents")
        
        print("Chunking documents...")
        chunks = self.chunk_documents(documents)
        print(f"Created {len(chunks)} chunks")
        
        print("Building vector index...")
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        print("Index built successfully")
    
    def retrieve(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query.
        
        Returns:
            List of dicts with 'content' and 'metadata' keys
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized. Call build_index first.")
        
        k = top_k or self.top_k
        
        # Retrieve documents with scores
        docs_and_scores = self.vector_store.similarity_search_with_score(
            query, k=k
        )
        
        results = []
        for doc, score in docs_and_scores:
            results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score)  # Lower is better for FAISS L2 distance
            })
        
        return results
    
    def save_index(self, path: str) -> None:
        """Save vector index to disk."""
        if self.vector_store is None:
            raise ValueError("No index to save")
        self.vector_store.save_local(path)
    
    def load_index(self, path: str) -> None:
        """Load vector index from disk."""
        self.vector_store = FAISS.load_local(
            path, 
            self.embeddings,
            allow_dangerous_deserialization=True
        )


if __name__ == "__main__":
    # Example usage
    retriever = RAGRetriever("../config.yaml")
    retriever.build_index("../data/policy_docs")
    
    # Test retrieval
    query = "What is the PTO policy?"
    results = retriever.retrieve(query)
    
    print(f"\nQuery: {query}")
    print(f"\nTop {len(results)} results:")
    for i, result in enumerate(results, 1):
        print(f"\n--- Result {i} (score: {result['score']:.4f}) ---")
        print(f"Source: {result['metadata']['source']}")
        print(f"Content: {result['content'][:200]}...")
