"""
LawConnect - PDF Text Extraction Module

This module extracts clean text from legal PDF documents stored in the docs/ folder.
It uses PyMuPDF (fitz) as the primary extractor with pdfplumber as fallback.

Usage:
    python scripts/pdf_extractor.py [--input-dir docs/] [--output-dir data/raw_text/]
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None
    print("Warning: PyMuPDF not installed. Install with: pip install PyMuPDF")

try:
    import pdfplumber
except ImportError:
    pdfplumber = None
    print("Warning: pdfplumber not installed. Install with: pip install pdfplumber")


class PDFExtractor:
    """
    Extracts text from PDF documents with multiple fallback strategies.
    """
    
    def __init__(self, input_dir: str, output_dir: str):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.extraction_log: List[Dict] = []
    
    def get_pdf_files(self) -> List[Path]:
        """Get all PDF files from input directory."""
        return list(self.input_dir.glob("*.pdf"))
    
    def extract_with_pymupdf(self, pdf_path: Path) -> Optional[str]:
        """
        Extract text using PyMuPDF (fitz).
        Best for well-structured PDFs with embedded text.
        """
        if fitz is None:
            return None
        
        try:
            doc = fitz.open(str(pdf_path))
            text_parts = []
            
            for page_num, page in enumerate(doc, 1):
                # Extract text with better formatting
                text = page.get_text("text")
                if text.strip():
                    text_parts.append(f"\n--- Page {page_num} ---\n")
                    text_parts.append(text)
            
            doc.close()
            return "".join(text_parts)
        
        except Exception as e:
            print(f"  PyMuPDF extraction failed: {e}")
            return None
    
    def extract_with_pdfplumber(self, pdf_path: Path) -> Optional[str]:
        """
        Extract text using pdfplumber.
        Better for tables and complex layouts.
        """
        if pdfplumber is None:
            return None
        
        try:
            text_parts = []
            
            with pdfplumber.open(str(pdf_path)) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    text = page.extract_text()
                    if text and text.strip():
                        text_parts.append(f"\n--- Page {page_num} ---\n")
                        text_parts.append(text)
            
            return "".join(text_parts)
        
        except Exception as e:
            print(f"  pdfplumber extraction failed: {e}")
            return None
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize extracted text.
        - Remove excessive whitespace
        - Fix common OCR issues
        - Normalize line breaks
        """
        if not text:
            return ""
        
        # Replace multiple spaces with single space
        import re
        text = re.sub(r'[ \t]+', ' ', text)
        
        # Replace multiple newlines with double newline (paragraph break)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Fix common OCR issues
        text = text.replace('ﬁ', 'fi')
        text = text.replace('ﬂ', 'fl')
        text = text.replace('–', '-')
        text = text.replace('—', '-')
        text = text.replace('"', '"')
        text = text.replace('"', '"')
        text = text.replace(''', "'")
        text = text.replace(''', "'")
        
        # Remove page headers/footers patterns (common in legal docs)
        # This is a heuristic - may need adjustment based on actual documents
        text = re.sub(r'\n--- Page \d+ ---\n', '\n\n', text)
        
        return text.strip()
    
    def extract_pdf(self, pdf_path: Path) -> Dict:
        """
        Extract text from a single PDF using available methods.
        Returns extraction result with metadata.
        """
        result = {
            "filename": pdf_path.name,
            "filepath": str(pdf_path),
            "extraction_time": datetime.now().isoformat(),
            "method": None,
            "success": False,
            "char_count": 0,
            "error": None
        }
        
        print(f"\nProcessing: {pdf_path.name}")
        
        # Try PyMuPDF first (faster and more reliable)
        text = self.extract_with_pymupdf(pdf_path)
        if text and len(text.strip()) > 100:
            result["method"] = "pymupdf"
            result["success"] = True
        else:
            # Fallback to pdfplumber
            text = self.extract_with_pdfplumber(pdf_path)
            if text and len(text.strip()) > 100:
                result["method"] = "pdfplumber"
                result["success"] = True
        
        if result["success"]:
            # Clean the extracted text
            text = self.clean_text(text)
            result["char_count"] = len(text)
            
            # Save to output file
            output_filename = pdf_path.stem + ".txt"
            output_path = self.output_dir / output_filename
            
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(text)
            
            result["output_file"] = str(output_path)
            print(f"  ✓ Extracted {result['char_count']:,} characters using {result['method']}")
        else:
            result["error"] = "Could not extract text with any available method"
            print(f"  ✗ Extraction failed")
        
        return result
    
    def extract_all(self) -> List[Dict]:
        """
        Extract text from all PDFs in the input directory.
        Returns list of extraction results.
        """
        pdf_files = self.get_pdf_files()
        
        if not pdf_files:
            print(f"No PDF files found in {self.input_dir}")
            return []
        
        print(f"Found {len(pdf_files)} PDF files to process")
        print("=" * 60)
        
        results = []
        for pdf_path in pdf_files:
            result = self.extract_pdf(pdf_path)
            results.append(result)
            self.extraction_log.append(result)
        
        # Summary
        successful = sum(1 for r in results if r["success"])
        print("\n" + "=" * 60)
        print(f"Extraction complete: {successful}/{len(results)} PDFs processed successfully")
        
        # Save extraction log
        log_path = self.output_dir / "_extraction_log.json"
        with open(log_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        print(f"Extraction log saved to: {log_path}")
        
        return results


def main():
    parser = argparse.ArgumentParser(
        description="Extract text from legal PDF documents"
    )
    parser.add_argument(
        "--input-dir", "-i",
        default="docs",
        help="Directory containing PDF files (default: docs/)"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="data/raw_text",
        help="Directory for extracted text files (default: data/raw_text/)"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run extraction test on first PDF only"
    )
    
    args = parser.parse_args()
    
    # Resolve paths relative to script location
    script_dir = Path(__file__).parent.parent
    input_dir = script_dir / args.input_dir
    output_dir = script_dir / args.output_dir
    
    if not input_dir.exists():
        print(f"Error: Input directory not found: {input_dir}")
        sys.exit(1)
    
    extractor = PDFExtractor(str(input_dir), str(output_dir))
    
    if args.test:
        pdf_files = extractor.get_pdf_files()
        if pdf_files:
            print("Running test extraction on first PDF...")
            result = extractor.extract_pdf(pdf_files[0])
            print(f"\nTest result: {'Success' if result['success'] else 'Failed'}")
        else:
            print("No PDF files found for testing")
    else:
        extractor.extract_all()


if __name__ == "__main__":
    main()
