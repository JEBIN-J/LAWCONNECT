"""
LawConnect - Text Chunker

Chunks legal sections into 500-800 token pieces for embedding generation.
Uses token-aware splitting with overlap to maintain context.

Usage:
    python scripts/chunker.py [--input-file data/structured_sections/all_sections.json]
                              [--output-file data/structured_sections/chunked_sections.json]
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict


@dataclass
class TextChunk:
    """Represents a chunk of legal text with metadata."""
    chunk_id: int
    act: str
    section: str
    title: str
    content: str
    token_count: int
    chapter: Optional[str] = None
    part: Optional[str] = None
    chunk_index: int = 0  # Index within the section (0 for first/only chunk)
    total_chunks: int = 1  # Total chunks for this section


class LegalTextChunker:
    """
    Chunks legal sections while preserving context and metadata.
    """
    
    def __init__(
        self,
        min_tokens: int = 500,
        max_tokens: int = 800,
        overlap_tokens: int = 100
    ):
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.chunk_counter = 0
    
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for text.
        Approximation: ~4 characters per token for English legal text.
        """
        return len(text) // 4
    
    def split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences while handling legal abbreviations.
        """
        import re
        
        # Common legal abbreviations that shouldn't split sentences
        abbreviations = [
            r'Art\.',
            r'Sec\.',
            r'S\.',
            r'No\.',
            r'Nos\.',
            r'vs\.',
            r'v\.',
            r'etc\.',
            r'i\.e\.',
            r'e\.g\.',
            r'Ch\.',
            r'Cl\.',
            r'Para\.',
            r'Sub-sec\.',
            r'U/s\.',
        ]
        
        # Replace abbreviations with placeholders
        placeholder_map = {}
        for i, abbr in enumerate(abbreviations):
            placeholder = f"__ABBR{i}__"
            text = re.sub(abbr, placeholder, text, flags=re.IGNORECASE)
            placeholder_map[placeholder] = abbr.replace('\\', '')
        
        # Split on sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # Restore abbreviations
        restored_sentences = []
        for sentence in sentences:
            for placeholder, original in placeholder_map.items():
                sentence = sentence.replace(placeholder, original)
            if sentence.strip():
                restored_sentences.append(sentence.strip())
        
        return restored_sentences
    
    def chunk_section(self, section: Dict) -> List[TextChunk]:
        """
        Chunk a single section into appropriately sized pieces.
        """
        content = section.get('content', '')
        token_estimate = self.estimate_tokens(content)
        
        # If section fits in one chunk, return as-is
        if token_estimate <= self.max_tokens:
            self.chunk_counter += 1
            return [TextChunk(
                chunk_id=self.chunk_counter,
                act=section['act'],
                section=section['section'],
                title=section['title'],
                content=content,
                token_count=token_estimate,
                chapter=section.get('chapter'),
                part=section.get('part'),
                chunk_index=0,
                total_chunks=1
            )]
        
        # Split into sentences
        sentences = self.split_into_sentences(content)
        
        chunks = []
        current_chunk = []
        current_tokens = 0
        chunk_index = 0
        
        for sentence in sentences:
            sentence_tokens = self.estimate_tokens(sentence)
            
            # If single sentence exceeds max, split it
            if sentence_tokens > self.max_tokens:
                # Flush current chunk if any
                if current_chunk:
                    self.chunk_counter += 1
                    chunks.append(TextChunk(
                        chunk_id=self.chunk_counter,
                        act=section['act'],
                        section=section['section'],
                        title=section['title'],
                        content=' '.join(current_chunk),
                        token_count=current_tokens,
                        chapter=section.get('chapter'),
                        part=section.get('part'),
                        chunk_index=chunk_index,
                        total_chunks=0  # Will update later
                    ))
                    chunk_index += 1
                    current_chunk = []
                    current_tokens = 0
                
                # Split long sentence by character limit
                words = sentence.split()
                temp_chunk = []
                temp_tokens = 0
                for word in words:
                    word_tokens = self.estimate_tokens(word)
                    if temp_tokens + word_tokens > self.max_tokens and temp_chunk:
                        self.chunk_counter += 1
                        chunks.append(TextChunk(
                            chunk_id=self.chunk_counter,
                            act=section['act'],
                            section=section['section'],
                            title=section['title'],
                            content=' '.join(temp_chunk),
                            token_count=temp_tokens,
                            chapter=section.get('chapter'),
                            part=section.get('part'),
                            chunk_index=chunk_index,
                            total_chunks=0
                        ))
                        chunk_index += 1
                        temp_chunk = []
                        temp_tokens = 0
                    temp_chunk.append(word)
                    temp_tokens += word_tokens
                
                if temp_chunk:
                    current_chunk = temp_chunk
                    current_tokens = temp_tokens
                continue
            
            # Check if adding this sentence exceeds max
            if current_tokens + sentence_tokens > self.max_tokens:
                # Save current chunk
                if current_chunk:
                    self.chunk_counter += 1
                    chunks.append(TextChunk(
                        chunk_id=self.chunk_counter,
                        act=section['act'],
                        section=section['section'],
                        title=section['title'],
                        content=' '.join(current_chunk),
                        token_count=current_tokens,
                        chapter=section.get('chapter'),
                        part=section.get('part'),
                        chunk_index=chunk_index,
                        total_chunks=0
                    ))
                    chunk_index += 1
                    
                    # Start new chunk with overlap
                    overlap_sentences = []
                    overlap_tokens = 0
                    for sent in reversed(current_chunk):
                        sent_tokens = self.estimate_tokens(sent)
                        if overlap_tokens + sent_tokens <= self.overlap_tokens:
                            overlap_sentences.insert(0, sent)
                            overlap_tokens += sent_tokens
                        else:
                            break
                    
                    current_chunk = overlap_sentences
                    current_tokens = overlap_tokens
            
            current_chunk.append(sentence)
            current_tokens += sentence_tokens
        
        # Save final chunk
        if current_chunk:
            self.chunk_counter += 1
            chunks.append(TextChunk(
                chunk_id=self.chunk_counter,
                act=section['act'],
                section=section['section'],
                title=section['title'],
                content=' '.join(current_chunk),
                token_count=current_tokens,
                chapter=section.get('chapter'),
                part=section.get('part'),
                chunk_index=chunk_index,
                total_chunks=0
            ))
        
        # Update total_chunks for all chunks in this section
        total = len(chunks)
        for chunk in chunks:
            chunk.total_chunks = total
        
        return chunks
    
    def chunk_all(self, sections: List[Dict]) -> List[TextChunk]:
        """
        Chunk all sections.
        """
        all_chunks = []
        
        for section in sections:
            chunks = self.chunk_section(section)
            all_chunks.extend(chunks)
        
        return all_chunks


def main():
    parser = argparse.ArgumentParser(
        description="Chunk legal sections for embedding generation"
    )
    parser.add_argument(
        "--input-file", "-i",
        default="data/structured_sections/all_sections.json",
        help="Input JSON file with parsed sections"
    )
    parser.add_argument(
        "--output-file", "-o",
        default="data/structured_sections/chunked_sections.json",
        help="Output JSON file with chunks"
    )
    parser.add_argument(
        "--min-tokens",
        type=int,
        default=500,
        help="Minimum tokens per chunk"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=800,
        help="Maximum tokens per chunk"
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=100,
        help="Overlap tokens between chunks"
    )
    
    args = parser.parse_args()
    
    # Resolve paths
    script_dir = Path(__file__).parent.parent
    input_file = script_dir / args.input_file
    output_file = script_dir / args.output_file
    
    if not input_file.exists():
        print(f"Error: Input file not found: {input_file}")
        print("Please run section_parser.py first.")
        return
    
    # Load sections
    print(f"Loading sections from: {input_file}")
    with open(input_file, 'r', encoding='utf-8') as f:
        sections = json.load(f)
    
    print(f"Loaded {len(sections)} sections")
    
    # Chunk sections
    chunker = LegalTextChunker(
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        overlap_tokens=args.overlap
    )
    
    chunks = chunker.chunk_all(sections)
    
    print(f"Generated {len(chunks)} chunks")
    
    # Calculate statistics
    token_counts = [c.token_count for c in chunks]
    avg_tokens = sum(token_counts) / len(token_counts) if token_counts else 0
    min_tokens = min(token_counts) if token_counts else 0
    max_tokens = max(token_counts) if token_counts else 0
    
    print(f"\nChunk Statistics:")
    print(f"  Total chunks: {len(chunks)}")
    print(f"  Avg tokens: {avg_tokens:.0f}")
    print(f"  Min tokens: {min_tokens}")
    print(f"  Max tokens: {max_tokens}")
    
    # Save chunks
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump([asdict(c) for c in chunks], f, indent=2, ensure_ascii=False)
    
    print(f"\nChunks saved to: {output_file}")


if __name__ == "__main__":
    main()
