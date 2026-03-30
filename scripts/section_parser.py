"""
LawConnect - Legal Section Parser

This module parses extracted text from Indian legal documents and identifies:
- Act names
- Section numbers
- Section titles
- Section content

It generates structured JSON output for downstream processing.

Usage:
    python scripts/section_parser.py [--input-dir data/raw_text/] [--output-dir data/structured_sections/]
"""

import os
import re
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class LegalSection:
    """Represents a parsed legal section."""
    act: str
    section: str
    title: str
    content: str
    chapter: Optional[str] = None
    part: Optional[str] = None
    source_file: Optional[str] = None


class IndianLegalPatterns:
    """
    Regex patterns for parsing Indian legal documents.
    Covers IPC, Constitution, BNS 2023, and other major acts.
    """
    
    # Section number patterns
    SECTION_PATTERNS = [
        # Standard: "Section 302" or "Section 302." or "Section 302:"
        r'(?:^|\n)\s*Section\s+(\d+[A-Z]?(?:\s*[-/]\s*\d+)?)\s*[.:\-]?\s*([^\n]+)?',
        # Short form: "Sec. 302" or "S. 302"
        r'(?:^|\n)\s*(?:Sec\.?|S\.)\s+(\d+[A-Z]?(?:\s*[-/]\s*\d+)?)\s*[.:\-]?\s*([^\n]+)?',
        # BNS style: "302." at start of line
        r'(?:^|\n)\s*(\d+[A-Z]?)\.\s+([A-Z][^\n]+)',
        # Constitutional articles: "Article 21" or "Art. 21"
        r'(?:^|\n)\s*(?:Article|Art\.?)\s+(\d+[A-Z]?(?:\s*[-/]\s*\d+)?)\s*[.:\-]?\s*([^\n]+)?',
    ]
    
    # Act name detection patterns
    ACT_PATTERNS = [
        r'Indian Penal Code',
        r'IPC',
        r'Bharatiya Nyaya Sanhita',
        r'BNS\s*(?:,?\s*)?2023',
        r'Constitution of India',
        r'Indian Evidence Act',
        r'Evidence Act',
        r'Code of Criminal Procedure',
        r'CrPC',
        r'Code of Civil Procedure',
        r'CPC',
        r'Companies Act',
        r'Company Law',
        r'Banking (?:Regulation )?Act',
        r'Banking Laws',
        r'Information Technology Act',
        r'IT Act',
        r'Cyber Laws?',
        r'Labour Laws?',
        r'Industrial Disputes Act',
        r'Contract Act',
        r'Indian Contract Act',
        r'Specific Relief Act',
        r'Transfer of Property Act',
        r'Limitation Act',
        r'Negotiable Instruments Act',
    ]
    
    # Chapter/Part patterns
    CHAPTER_PATTERN = r'(?:^|\n)\s*(?:CHAPTER|Chapter)\s+([IVXLCDM]+|\d+)\s*[.:\-]?\s*([^\n]+)?'
    PART_PATTERN = r'(?:^|\n)\s*(?:PART|Part)\s+([IVXLCDM]+|\d+)\s*[.:\-]?\s*([^\n]+)?'
    
    # Act name normalization mapping
    ACT_NORMALIZATION = {
        'IPC': 'Indian Penal Code',
        'BNS': 'Bharatiya Nyaya Sanhita, 2023',
        'BNS 2023': 'Bharatiya Nyaya Sanhita, 2023',
        'CrPC': 'Code of Criminal Procedure',
        'CPC': 'Code of Civil Procedure',
        'IT Act': 'Information Technology Act',
    }


class SectionParser:
    """
    Parses legal documents to extract structured sections.
    """
    
    def __init__(self, input_dir: str, output_dir: str):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.patterns = IndianLegalPatterns()
        self.all_sections: List[LegalSection] = []
    
    def get_text_files(self) -> List[Path]:
        """Get all text files from input directory."""
        return list(self.input_dir.glob("*.txt"))
    
    def detect_act_name(self, text: str, filename: str) -> str:
        """
        Detect the primary act name from document text and filename.
        """
        # First check filename for clues
        filename_lower = filename.lower()
        
        # Direct mappings based on common filenames
        if 'penal code' in filename_lower or 'ipc' in filename_lower:
            return 'Indian Penal Code'
        elif 'bns' in filename_lower:
            return 'Bharatiya Nyaya Sanhita, 2023'
        elif 'constitution' in filename_lower:
            return 'Constitution of India'
        elif 'evidence' in filename_lower:
            return 'Indian Evidence Act'
        elif 'banking' in filename_lower:
            return 'Banking Laws'
        elif 'labour' in filename_lower or 'labor' in filename_lower:
            return 'Labour Laws'
        elif 'cyber' in filename_lower or 'information technology' in filename_lower:
            return 'Cyber Laws'
        elif 'company' in filename_lower or 'companies' in filename_lower:
            return 'Company Law'
        elif 'contract' in filename_lower:
            return 'Indian Contract Act'
        
        # Search in text for act patterns
        text_sample = text[:5000]  # Check first 5000 chars
        for pattern in self.patterns.ACT_PATTERNS:
            match = re.search(pattern, text_sample, re.IGNORECASE)
            if match:
                act_name = match.group(0).strip()
                # Normalize if needed
                return self.patterns.ACT_NORMALIZATION.get(act_name, act_name)
        
        # Fallback: use cleaned filename
        return filename.replace('.txt', '').replace('_', ' ').title()
    
    def extract_sections_generic(self, text: str, act_name: str, source_file: str) -> List[LegalSection]:
        """
        Generic section extraction using multiple patterns.
        """
        sections = []
        current_chapter = None
        current_part = None
        
        # Find all chapter markers
        chapter_matches = list(re.finditer(self.patterns.CHAPTER_PATTERN, text, re.IGNORECASE))
        part_matches = list(re.finditer(self.patterns.PART_PATTERN, text, re.IGNORECASE))
        
        # Build chapter/part position map
        chapter_map = {m.start(): f"Chapter {m.group(1)}: {m.group(2) or ''}".strip() 
                       for m in chapter_matches}
        part_map = {m.start(): f"Part {m.group(1)}: {m.group(2) or ''}".strip() 
                    for m in part_matches}
        
        # Find all sections using multiple patterns
        all_section_matches = []
        for pattern in self.patterns.SECTION_PATTERNS:
            matches = list(re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE))
            for m in matches:
                all_section_matches.append({
                    'start': m.start(),
                    'end': m.end(),
                    'section_num': m.group(1),
                    'title': m.group(2) if len(m.groups()) > 1 else None,
                    'match': m
                })
        
        # Sort by position and deduplicate
        all_section_matches.sort(key=lambda x: x['start'])
        
        # Remove overlapping matches
        filtered_matches = []
        last_end = -1
        for match in all_section_matches:
            if match['start'] >= last_end:
                filtered_matches.append(match)
                last_end = match['end']
        
        # Extract content for each section
        for i, match in enumerate(filtered_matches):
            section_num = match['section_num'].strip()
            title = (match['title'] or '').strip()
            
            # Find content (text until next section or chapter)
            content_start = match['end']
            if i + 1 < len(filtered_matches):
                content_end = filtered_matches[i + 1]['start']
            else:
                # Last section - take up to 2000 chars or end of text
                content_end = min(content_start + 2000, len(text))
            
            content = text[content_start:content_end].strip()
            
            # Clean up content
            content = self._clean_section_content(content)
            
            # Skip if content is too short (likely a parsing error)
            if len(content) < 20:
                continue
            
            # Determine chapter/part for this section
            for pos, chapter in sorted(chapter_map.items()):
                if pos < match['start']:
                    current_chapter = chapter
            for pos, part in sorted(part_map.items()):
                if pos < match['start']:
                    current_part = part
            
            section = LegalSection(
                act=act_name,
                section=section_num,
                title=title if title else f"Section {section_num}",
                content=content,
                chapter=current_chapter,
                part=current_part,
                source_file=source_file
            )
            sections.append(section)
        
        return sections
    
    def extract_sections_constitution(self, text: str, source_file: str) -> List[LegalSection]:
        """
        Specialized extraction for Constitution of India (Articles instead of Sections).
        """
        sections = []
        
        # Pattern for articles
        article_pattern = r'(?:^|\n)\s*(?:Article|Art\.?)\s+(\d+[A-Z]?(?:\([a-z0-9]+\))?)\s*[.:\-]?\s*([^\n]+)?'
        
        matches = list(re.finditer(article_pattern, text, re.IGNORECASE | re.MULTILINE))
        
        for i, match in enumerate(matches):
            article_num = match.group(1).strip()
            title = (match.group(2) or '').strip()
            
            # Find content
            content_start = match.end()
            if i + 1 < len(matches):
                content_end = matches[i + 1].start()
            else:
                content_end = min(content_start + 2000, len(text))
            
            content = text[content_start:content_end].strip()
            content = self._clean_section_content(content)
            
            if len(content) < 20:
                continue
            
            section = LegalSection(
                act='Constitution of India',
                section=f"Article {article_num}",
                title=title if title else f"Article {article_num}",
                content=content,
                source_file=source_file
            )
            sections.append(section)
        
        return sections
    
    def _clean_section_content(self, content: str) -> str:
        """Clean section content."""
        # Remove excessive whitespace
        content = re.sub(r'\s+', ' ', content)
        
        # Remove page numbers and headers
        content = re.sub(r'\d+\s*(?:of|/)\s*\d+', '', content)
        
        # Trim to reasonable length
        if len(content) > 2000:
            # Try to end at a sentence
            last_period = content[:2000].rfind('.')
            if last_period > 500:
                content = content[:last_period + 1]
            else:
                content = content[:2000] + '...'
        
        return content.strip()
    
    def parse_document(self, text_file: Path) -> List[LegalSection]:
        """
        Parse a single document and extract all sections.
        """
        print(f"\nParsing: {text_file.name}")
        
        with open(text_file, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Detect act name
        act_name = self.detect_act_name(text, text_file.name)
        print(f"  Detected act: {act_name}")
        
        # Choose extraction strategy based on act type
        if 'constitution' in act_name.lower():
            sections = self.extract_sections_constitution(text, text_file.name)
        else:
            sections = self.extract_sections_generic(text, act_name, text_file.name)
        
        print(f"  Extracted {len(sections)} sections")
        
        return sections
    
    def parse_all(self) -> List[LegalSection]:
        """
        Parse all documents and save structured output.
        """
        text_files = self.get_text_files()
        
        if not text_files:
            print(f"No text files found in {self.input_dir}")
            print("Please run pdf_extractor.py first.")
            return []
        
        print(f"Found {len(text_files)} text files to parse")
        print("=" * 60)
        
        all_sections = []
        
        for text_file in text_files:
            sections = self.parse_document(text_file)
            all_sections.extend(sections)
            
            # Save per-document output
            output_filename = text_file.stem + "_sections.json"
            output_path = self.output_dir / output_filename
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump([asdict(s) for s in sections], f, indent=2, ensure_ascii=False)
        
        # Save combined output
        combined_path = self.output_dir / "all_sections.json"
        with open(combined_path, 'w', encoding='utf-8') as f:
            json.dump([asdict(s) for s in all_sections], f, indent=2, ensure_ascii=False)
        
        # Summary statistics
        print("\n" + "=" * 60)
        print("Parsing Summary:")
        print(f"  Total sections extracted: {len(all_sections)}")
        
        # Count by act
        act_counts = {}
        for section in all_sections:
            act_counts[section.act] = act_counts.get(section.act, 0) + 1
        
        print("\n  Sections per Act:")
        for act, count in sorted(act_counts.items()):
            print(f"    - {act}: {count}")
        
        print(f"\n  Output saved to: {combined_path}")
        
        self.all_sections = all_sections
        return all_sections
    
    def validate(self) -> Dict:
        """
        Validate parsed sections for quality.
        """
        if not self.all_sections:
            combined_path = self.output_dir / "all_sections.json"
            if combined_path.exists():
                with open(combined_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.all_sections = [LegalSection(**s) for s in data]
        
        validation_results = {
            "total_sections": len(self.all_sections),
            "sections_with_title": 0,
            "sections_with_content": 0,
            "avg_content_length": 0,
            "issues": []
        }
        
        content_lengths = []
        
        for section in self.all_sections:
            if section.title and len(section.title) > 3:
                validation_results["sections_with_title"] += 1
            else:
                validation_results["issues"].append(
                    f"Missing title: {section.act} {section.section}"
                )
            
            if section.content and len(section.content) > 50:
                validation_results["sections_with_content"] += 1
                content_lengths.append(len(section.content))
            else:
                validation_results["issues"].append(
                    f"Short content: {section.act} {section.section}"
                )
        
        if content_lengths:
            validation_results["avg_content_length"] = sum(content_lengths) / len(content_lengths)
        
        print("\nValidation Results:")
        print(f"  Total sections: {validation_results['total_sections']}")
        print(f"  With titles: {validation_results['sections_with_title']}")
        print(f"  With content: {validation_results['sections_with_content']}")
        print(f"  Avg content length: {validation_results['avg_content_length']:.0f} chars")
        
        if validation_results["issues"]:
            print(f"\n  Issues found: {len(validation_results['issues'])}")
            for issue in validation_results["issues"][:10]:
                print(f"    - {issue}")
            if len(validation_results["issues"]) > 10:
                print(f"    ... and {len(validation_results['issues']) - 10} more")
        
        return validation_results


def main():
    parser = argparse.ArgumentParser(
        description="Parse legal documents to extract structured sections"
    )
    parser.add_argument(
        "--input-dir", "-i",
        default="data/raw_text",
        help="Directory containing extracted text files (default: data/raw_text/)"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="data/structured_sections",
        help="Directory for structured JSON output (default: data/structured_sections/)"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate existing parsed sections"
    )
    
    args = parser.parse_args()
    
    # Resolve paths relative to script location
    script_dir = Path(__file__).parent.parent
    input_dir = script_dir / args.input_dir
    output_dir = script_dir / args.output_dir
    
    parser_instance = SectionParser(str(input_dir), str(output_dir))
    
    if args.validate:
        parser_instance.validate()
    else:
        if not input_dir.exists():
            print(f"Error: Input directory not found: {input_dir}")
            print("Please run pdf_extractor.py first.")
            return
        
        parser_instance.parse_all()
        parser_instance.validate()


if __name__ == "__main__":
    main()
