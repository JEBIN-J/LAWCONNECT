"""
LawConnect - RAG Pipeline

Retrieval-Augmented Generation pipeline for legal queries.
Combines vector search with LLM inference.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

try:
    import faiss
except ImportError:
    faiss = None

from .prompts import format_context, create_query_prompt


class RAGPipeline:
    """
    Retrieval-Augmented Generation pipeline for legal queries.
    """
    
    def __init__(
        self,
        embeddings_dir: str,
        model_name: Optional[str] = None
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            embeddings_dir: Directory containing FAISS index and metadata
            model_name: Override embedding model name (uses config if not specified)
        """
        self.embeddings_dir = Path(embeddings_dir)
        self.model = None
        self.index = None
        self.metadata = None
        self.config = None
        self._loaded = False
    
    def load(self) -> bool:
        """
        Load the embedding model, FAISS index, and metadata.
        
        Returns:
            True if loading was successful
        """
        if self._loaded:
            return True
        
        if faiss is None:
            raise ImportError("faiss is required. Install with: pip install faiss-cpu")
        if SentenceTransformer is None:
            raise ImportError("sentence-transformers is required.")
        
        # Load config
        config_path = self.embeddings_dir / "config.json"
        if config_path.exists():
            with open(config_path, 'r') as f:
                self.config = json.load(f)
        else:
            raise FileNotFoundError(f"Config not found: {config_path}")
        
        # Load embedding model
        print(f"Loading embedding model: {self.config['model_name']}")
        self.model = SentenceTransformer(self.config['model_name'])
        
        # Load FAISS index
        index_path = self.embeddings_dir / "faiss_index.bin"
        if index_path.exists():
            self.index = faiss.read_index(str(index_path))
            print(f"Loaded FAISS index with {self.index.ntotal} vectors")
        else:
            raise FileNotFoundError(f"Index not found: {index_path}")
        
        # Load metadata
        metadata_path = self.embeddings_dir / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
            print(f"Loaded metadata for {len(self.metadata)} sections")
        else:
            raise FileNotFoundError(f"Metadata not found: {metadata_path}")
        
        self._loaded = True
        return True
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.3
    ) -> List[Dict]:
        """
        Retrieve relevant sections for a query.
        
        Args:
            query: The user's legal question
            top_k: Number of sections to retrieve
            min_score: Minimum relevance score threshold
        
        Returns:
            List of relevant sections with scores
        """
        if not self._loaded:
            self.load()
        
        # Generate query embedding
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        # Search index
        scores, indices = self.index.search(
            query_embedding.astype(np.float32),
            top_k
        )
        
        # Build results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.metadata) and score >= min_score:
                result = self.metadata[idx].copy()
                result['score'] = float(score)
                results.append(result)
        
        return results
    
    def build_context(self, sections: List[Dict], max_tokens: int = 2000) -> str:
        """
        Build context string from retrieved sections.
        
        Args:
            sections: Retrieved sections
            max_tokens: Maximum approximate tokens for context
        
        Returns:
            Formatted context string
        """
        # Estimate tokens (4 chars per token)
        max_chars = max_tokens * 4
        
        context_sections = []
        total_chars = 0
        
        for section in sections:
            section_text = format_context([section])
            if total_chars + len(section_text) > max_chars:
                break
            context_sections.append(section)
            total_chars += len(section_text)
        
        return format_context(context_sections)
    
    def create_grounded_prompt(
        self,
        query: str,
        top_k: int = 5
    ) -> Tuple[str, List[Dict]]:
        """
        Create a grounded prompt with retrieved context.
        
        Args:
            query: User's legal question
            top_k: Number of sections to retrieve
        
        Returns:
            Tuple of (prompt_string, retrieved_sections)
        """
        # Retrieve relevant sections
        sections = self.retrieve(query, top_k=top_k)
        
        if not sections:
            # No relevant sections found
            context = "No relevant legal sections found in the database."
        else:
            context = self.build_context(sections)
        
        # Create prompt
        prompt = create_query_prompt(query, context)
        
        return prompt, sections
    
    def get_stats(self) -> Dict:
        """Get pipeline statistics."""
        if not self._loaded:
            return {
                "loaded": False,
                "total_sections": 0
            }
        
        return {
            "loaded": True,
            "total_sections": len(self.metadata) if self.metadata else 0,
            "index_size": self.index.ntotal if self.index else 0,
            "model_name": self.config.get('model_name', 'unknown') if self.config else 'unknown',
            "embedding_dim": self.config.get('embedding_dim', 0) if self.config else 0
        }


# Singleton instance
_rag_pipeline = None


def get_rag_pipeline(embeddings_dir: str = "embeddings") -> RAGPipeline:
    """
    Get or create the RAG pipeline singleton.
    
    Args:
        embeddings_dir: Directory containing embeddings and index
    
    Returns:
        RAGPipeline instance
    """
    global _rag_pipeline
    
    if _rag_pipeline is None:
        _rag_pipeline = RAGPipeline(embeddings_dir)
    
    return _rag_pipeline
