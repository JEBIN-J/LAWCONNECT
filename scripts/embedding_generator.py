"""
LawConnect - Embedding Generator

Generates embeddings for chunked legal sections using sentence-transformers
and stores them in a FAISS index for efficient retrieval.

Usage:
    python scripts/embedding_generator.py [--input-file data/structured_sections/chunked_sections.json]
                                          [--output-dir embeddings/]
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None
    print("Warning: sentence-transformers not installed. Install with: pip install sentence-transformers")

try:
    import faiss
except ImportError:
    faiss = None
    print("Warning: faiss not installed. Install with: pip install faiss-cpu")

from tqdm import tqdm


class EmbeddingGenerator:
    """
    Generates embeddings and creates FAISS index for legal text chunks.
    """
    
    # Recommended embedding models for legal text
    MODELS = {
        'default': 'sentence-transformers/all-MiniLM-L6-v2',  # Fast, good quality
        'legal': 'BAAI/bge-small-en-v1.5',  # Better for domain-specific text
        'multilingual': 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'  # For Hindi/English mix
    }
    
    def __init__(
        self,
        model_name: str = 'default',
        batch_size: int = 32
    ):
        if SentenceTransformer is None:
            raise ImportError("sentence-transformers is required. Install with: pip install sentence-transformers")
        
        self.model_name = self.MODELS.get(model_name, model_name)
        self.batch_size = batch_size
        
        print(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"Embedding dimension: {self.embedding_dim}")
    
    def generate_embeddings(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        """
        print(f"Generating embeddings for {len(texts)} texts...")
        
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True  # L2 normalize for cosine similarity
        )
        
        return embeddings
    
    def create_search_text(self, chunk: Dict) -> str:
        """
        Create searchable text from chunk including metadata.
        This helps improve retrieval by including act/section info.
        """
        parts = []
        
        # Add act and section as context
        if chunk.get('act'):
            parts.append(f"Act: {chunk['act']}")
        if chunk.get('section'):
            parts.append(f"Section: {chunk['section']}")
        if chunk.get('title'):
            parts.append(f"Title: {chunk['title']}")
        
        # Add main content
        if chunk.get('content'):
            parts.append(chunk['content'])
        
        return ' '.join(parts)
    
    def process_chunks(self, chunks: List[Dict], output_dir: Path) -> Dict:
        """
        Process chunks: generate embeddings and create FAISS index.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create search texts
        print("Preparing texts for embedding...")
        search_texts = [self.create_search_text(chunk) for chunk in chunks]
        
        # Generate embeddings
        embeddings = self.generate_embeddings(search_texts)
        
        # Create FAISS index
        print("Creating FAISS index...")
        if faiss is None:
            raise ImportError("faiss is required. Install with: pip install faiss-cpu")
        
        # Use IndexFlatIP for cosine similarity (since embeddings are normalized)
        index = faiss.IndexFlatIP(self.embedding_dim)
        index.add(embeddings.astype(np.float32))
        
        # Save FAISS index
        index_path = output_dir / "faiss_index.bin"
        faiss.write_index(index, str(index_path))
        print(f"FAISS index saved to: {index_path}")
        
        # Save embeddings as numpy array (for backup/debugging)
        embeddings_path = output_dir / "embeddings.npy"
        np.save(embeddings_path, embeddings)
        print(f"Embeddings saved to: {embeddings_path}")
        
        # Save metadata (chunk info without content for faster loading)
        metadata = []
        for i, chunk in enumerate(chunks):
            meta = {
                'chunk_id': chunk.get('chunk_id', i),
                'act': chunk.get('act', ''),
                'section': chunk.get('section', ''),
                'title': chunk.get('title', ''),
                'chapter': chunk.get('chapter'),
                'part': chunk.get('part'),
                'token_count': chunk.get('token_count', 0),
                'chunk_index': chunk.get('chunk_index', 0),
                'total_chunks': chunk.get('total_chunks', 1),
                'content': chunk.get('content', '')  # Include content for retrieval
            }
            metadata.append(meta)
        
        metadata_path = output_dir / "metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        print(f"Metadata saved to: {metadata_path}")
        
        # Save config
        config = {
            'model_name': self.model_name,
            'embedding_dim': self.embedding_dim,
            'num_chunks': len(chunks),
            'index_type': 'IndexFlatIP'
        }
        config_path = output_dir / "config.json"
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)
        print(f"Config saved to: {config_path}")
        
        return {
            'num_chunks': len(chunks),
            'embedding_dim': self.embedding_dim,
            'index_path': str(index_path),
            'metadata_path': str(metadata_path)
        }


class VectorStore:
    """
    Interface for querying the FAISS vector store.
    Used by the RAG pipeline during inference.
    """
    
    def __init__(self, embeddings_dir: str):
        self.embeddings_dir = Path(embeddings_dir)
        
        if faiss is None:
            raise ImportError("faiss is required. Install with: pip install faiss-cpu")
        if SentenceTransformer is None:
            raise ImportError("sentence-transformers is required.")
        
        # Load config
        config_path = self.embeddings_dir / "config.json"
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        # Load model
        print(f"Loading embedding model: {self.config['model_name']}")
        self.model = SentenceTransformer(self.config['model_name'])
        
        # Load FAISS index
        index_path = self.embeddings_dir / "faiss_index.bin"
        self.index = faiss.read_index(str(index_path))
        print(f"Loaded FAISS index with {self.index.ntotal} vectors")
        
        # Load metadata
        metadata_path = self.embeddings_dir / "metadata.json"
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Search for most relevant chunks given a query.
        
        Returns:
            List of dicts with 'score', 'chunk_id', 'act', 'section', 'title', 'content'
        """
        # Generate query embedding
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        # Search index
        scores, indices = self.index.search(query_embedding.astype(np.float32), top_k)
        
        # Build results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.metadata):
                result = self.metadata[idx].copy()
                result['score'] = float(score)
                results.append(result)
        
        return results


def main():
    parser = argparse.ArgumentParser(
        description="Generate embeddings and create FAISS index"
    )
    parser.add_argument(
        "--input-file", "-i",
        default="data/structured_sections/chunked_sections.json",
        help="Input JSON file with chunks"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="embeddings",
        help="Output directory for embeddings and index"
    )
    parser.add_argument(
        "--model",
        default="default",
        choices=['default', 'legal', 'multilingual'],
        help="Embedding model to use"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding generation"
    )
    parser.add_argument(
        "--test-query",
        help="Test search with a sample query after indexing"
    )
    
    args = parser.parse_args()
    
    # Resolve paths
    script_dir = Path(__file__).parent.parent
    input_file = script_dir / args.input_file
    output_dir = script_dir / args.output_dir
    
    if not input_file.exists():
        print(f"Error: Input file not found: {input_file}")
        print("Please run chunker.py first.")
        return
    
    # Load chunks
    print(f"Loading chunks from: {input_file}")
    with open(input_file, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    print(f"Loaded {len(chunks)} chunks")
    
    # Generate embeddings
    generator = EmbeddingGenerator(
        model_name=args.model,
        batch_size=args.batch_size
    )
    
    result = generator.process_chunks(chunks, output_dir)
    
    print("\n" + "=" * 60)
    print("Embedding generation complete!")
    print(f"  Total chunks indexed: {result['num_chunks']}")
    print(f"  Embedding dimension: {result['embedding_dim']}")
    
    # Test search if requested
    if args.test_query:
        print("\n" + "=" * 60)
        print(f"Testing search with query: '{args.test_query}'")
        
        store = VectorStore(str(output_dir))
        results = store.search(args.test_query, top_k=3)
        
        print("\nTop 3 results:")
        for i, r in enumerate(results, 1):
            print(f"\n{i}. [{r['act']} - {r['section']}] (score: {r['score']:.4f})")
            print(f"   Title: {r['title']}")
            print(f"   Content: {r['content'][:200]}...")


if __name__ == "__main__":
    main()
