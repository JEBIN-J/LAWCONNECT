"""
LawConnect - Instruction Dataset Generator

Generates instruction-style training samples from extracted legal sections
for fine-tuning Gemma 2B with LoRA.

Usage:
    python scripts/dataset_generator.py [--input-file data/structured_sections/all_sections.json]
                                        [--output-dir data/instruction_dataset/]
"""

import json
import random
import argparse
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
import re


@dataclass
class InstructionSample:
    """Represents a training sample for instruction fine-tuning."""
    instruction: str
    context: str
    response: Dict


class InstructionGenerator:
    """
    Generates diverse instruction-style training samples from legal sections.
    """
    
    # Question templates for different types
    DIRECT_QUESTION_TEMPLATES = [
        "What is {section_ref}?",
        "Explain {section_ref} of {act}.",
        "What does {section_ref} say?",
        "Define {title} under {act}.",
        "What is the legal definition of {title}?",
        "Describe the provisions of {section_ref}.",
        "What are the key points of {section_ref}?",
        "Summarize {section_ref} of {act}.",
    ]
    
    PUNISHMENT_TEMPLATES = [
        "What is the punishment for {title} under Indian law?",
        "What are the penalties under {section_ref}?",
        "What sentence can be given for {title}?",
        "What is the legal consequence for violating {section_ref}?",
    ]
    
    SCENARIO_TEMPLATES = [
        "A person commits {title}. What law applies?",
        "If someone violates {section_ref}, what are the consequences?",
        "In a case involving {title}, which section of {act} is relevant?",
        "A dispute arises regarding {title}. What does the law say?",
        "Someone is charged under {section_ref}. What does this section cover?",
    ]
    
    EXPLANATION_TEMPLATES = [
        "Explain {section_ref} in simple terms.",
        "What does {title} mean in layman's language?",
        "Can you simplify the meaning of {section_ref}?",
        "Break down {section_ref} for a common person.",
        "Explain the essence of {title} under {act}.",
    ]
    
    COMPARISON_TEMPLATES = [
        "What is the difference between {title} and related offenses?",
        "How does {section_ref} differ from similar provisions?",
    ]
    
    # Standard disclaimer
    DISCLAIMER = "This information is for educational purposes only. For legal advice specific to your situation, please consult a qualified lawyer."
    
    def __init__(self):
        self.sample_counter = 0
    
    def extract_section_ref(self, section: Dict) -> str:
        """Create a readable section reference."""
        act_short = self._get_act_abbreviation(section['act'])
        sec_num = section['section']
        
        if 'Article' in sec_num:
            return sec_num
        
        return f"Section {sec_num}"
    
    def _get_act_abbreviation(self, act_name: str) -> str:
        """Get standard abbreviation for an act."""
        abbreviations = {
            'Indian Penal Code': 'IPC',
            'Bharatiya Nyaya Sanhita, 2023': 'BNS',
            'Constitution of India': 'Constitution',
            'Indian Evidence Act': 'Evidence Act',
            'Code of Criminal Procedure': 'CrPC',
            'Code of Civil Procedure': 'CPC',
            'Information Technology Act': 'IT Act',
        }
        return abbreviations.get(act_name, act_name)
    
    def _clean_title(self, title: str) -> str:
        """Clean section title for use in questions."""
        # Remove section numbers from title
        title = re.sub(r'^Section\s+\d+[A-Z]?\s*[-:.]?\s*', '', title)
        title = re.sub(r'^Article\s+\d+[A-Z]?\s*[-:.]?\s*', '', title)
        return title.strip()
    
    def _extract_key_concepts(self, content: str) -> List[str]:
        """Extract key legal concepts from content."""
        # Simple keyword extraction - could be enhanced with NLP
        keywords = []
        
        # Look for defined terms
        definitions = re.findall(r'"([^"]+)"', content)
        keywords.extend(definitions[:3])
        
        # Look for punishment mentions
        if 'imprisonment' in content.lower() or 'fine' in content.lower():
            keywords.append('punishment provisions')
        
        return keywords
    
    def _generate_answer(self, section: Dict) -> str:
        """Generate a comprehensive answer based on section content."""
        content = section['content']
        title = self._clean_title(section['title'])
        section_ref = self.extract_section_ref(section)
        act = section['act']
        
        # Build answer
        answer_parts = []
        
        # Opening statement
        answer_parts.append(f"{section_ref} of {act} deals with {title}.")
        
        # Main content (summarized if too long)
        if len(content) > 500:
            # Take first meaningful part
            sentences = content.split('.')
            summary = '. '.join(sentences[:3]) + '.'
            answer_parts.append(summary)
        else:
            answer_parts.append(content)
        
        return ' '.join(answer_parts)
    
    def _generate_explanation(self, section: Dict) -> str:
        """Generate a simplified explanation."""
        content = section['content']
        title = self._clean_title(section['title'])
        
        # Simplify legal language
        explanation = content
        
        # Replace common legal terms with simpler ones
        replacements = [
            ('hereinafter', 'from now on'),
            ('notwithstanding', 'despite'),
            ('heretofore', 'before this'),
            ('whereby', 'by which'),
            ('thereof', 'of it'),
            ('therein', 'in it'),
            ('prima facie', 'at first glance'),
            ('inter alia', 'among other things'),
            ('bona fide', 'genuine/in good faith'),
        ]
        
        for old, new in replacements:
            explanation = re.sub(old, new, explanation, flags=re.IGNORECASE)
        
        return f"In simple terms, {title.lower()} refers to: {explanation[:400]}..."
    
    def generate_direct_questions(self, section: Dict) -> List[InstructionSample]:
        """Generate direct legal questions about a section."""
        samples = []
        
        section_ref = self.extract_section_ref(section)
        act = section['act']
        title = self._clean_title(section['title'])
        
        # Select 2-3 random templates
        templates = random.sample(self.DIRECT_QUESTION_TEMPLATES, min(3, len(self.DIRECT_QUESTION_TEMPLATES)))
        
        for template in templates:
            instruction = template.format(
                section_ref=section_ref,
                act=act,
                title=title
            )
            
            context = f"{act} - {section_ref}: {section['title']}\n\n{section['content']}"
            
            response = {
                "answer": self._generate_answer(section),
                "relevant_law": [f"{act} {section_ref}"],
                "explanation": self._generate_explanation(section),
                "disclaimer": self.DISCLAIMER
            }
            
            self.sample_counter += 1
            samples.append(InstructionSample(
                instruction=instruction,
                context=context,
                response=response
            ))
        
        return samples
    
    def generate_scenario_questions(self, section: Dict) -> List[InstructionSample]:
        """Generate scenario-based questions."""
        samples = []
        
        section_ref = self.extract_section_ref(section)
        act = section['act']
        title = self._clean_title(section['title'])
        
        # Use 1-2 scenario templates
        templates = random.sample(self.SCENARIO_TEMPLATES, min(2, len(self.SCENARIO_TEMPLATES)))
        
        for template in templates:
            instruction = template.format(
                section_ref=section_ref,
                act=act,
                title=title
            )
            
            context = f"{act} - {section_ref}: {section['title']}\n\n{section['content']}"
            
            response = {
                "answer": f"{section_ref} of {act} would apply in this scenario. {self._generate_answer(section)}",
                "relevant_law": [f"{act} {section_ref}"],
                "explanation": f"This situation falls under the provisions of {title} as defined in {act}.",
                "disclaimer": self.DISCLAIMER
            }
            
            self.sample_counter += 1
            samples.append(InstructionSample(
                instruction=instruction,
                context=context,
                response=response
            ))
        
        return samples
    
    def generate_explanation_questions(self, section: Dict) -> List[InstructionSample]:
        """Generate plain-language explanation questions."""
        samples = []
        
        section_ref = self.extract_section_ref(section)
        act = section['act']
        title = self._clean_title(section['title'])
        
        template = random.choice(self.EXPLANATION_TEMPLATES)
        instruction = template.format(
            section_ref=section_ref,
            act=act,
            title=title
        )
        
        context = f"{act} - {section_ref}: {section['title']}\n\n{section['content']}"
        
        response = {
            "answer": self._generate_explanation(section),
            "relevant_law": [f"{act} {section_ref}"],
            "explanation": f"This is a simplified explanation of {section_ref}.",
            "disclaimer": self.DISCLAIMER
        }
        
        self.sample_counter += 1
        samples.append(InstructionSample(
            instruction=instruction,
            context=context,
            response=response
        ))
        
        return samples
    
    def generate_low_confidence_samples(self) -> List[InstructionSample]:
        """
        Generate samples where the model should defer to a lawyer.
        These help the model learn when NOT to provide advice.
        """
        samples = []
        
        out_of_scope_questions = [
            "Should I file a case against my neighbor?",
            "Will I win this legal battle?",
            "How much compensation will I get?",
            "Is this contract legally valid?",
            "What is the best course of action for my case?",
            "Should I settle or go to court?",
            "What are my chances of winning an appeal?",
            "Is my employer violating labor laws?",
        ]
        
        for question in out_of_scope_questions:
            response = {
                "answer": "I cannot provide specific legal advice for your situation. The outcome depends on many factors specific to your case.",
                "relevant_law": [],
                "explanation": "Legal matters require careful analysis of specific facts, evidence, and circumstances that only a qualified lawyer can properly assess.",
                "disclaimer": "Please consult a qualified lawyer who can review your specific situation and provide appropriate legal guidance."
            }
            
            self.sample_counter += 1
            samples.append(InstructionSample(
                instruction=question,
                context="No specific legal context available for this general query.",
                response=response
            ))
        
        return samples
    
    def generate_all(self, sections: List[Dict]) -> List[InstructionSample]:
        """Generate all instruction samples from sections."""
        all_samples = []
        
        print(f"Generating instruction samples from {len(sections)} sections...")
        
        for section in sections:
            # Skip sections with very short content
            if len(section.get('content', '')) < 50:
                continue
            
            # Generate different types of questions
            all_samples.extend(self.generate_direct_questions(section))
            all_samples.extend(self.generate_scenario_questions(section))
            all_samples.extend(self.generate_explanation_questions(section))
        
        # Add low-confidence samples
        all_samples.extend(self.generate_low_confidence_samples())
        
        # Shuffle samples
        random.shuffle(all_samples)
        
        return all_samples


def main():
    parser = argparse.ArgumentParser(
        description="Generate instruction dataset for LoRA fine-tuning"
    )
    parser.add_argument(
        "--input-file", "-i",
        default="data/structured_sections/all_sections.json",
        help="Input JSON file with parsed sections"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="data/instruction_dataset",
        help="Output directory for instruction dataset"
    )
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.9,
        help="Fraction of data for training (default: 0.9)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    
    args = parser.parse_args()
    
    random.seed(args.seed)
    
    # Resolve paths
    script_dir = Path(__file__).parent.parent
    input_file = script_dir / args.input_file
    output_dir = script_dir / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not input_file.exists():
        print(f"Error: Input file not found: {input_file}")
        print("Please run section_parser.py first.")
        return
    
    # Load sections
    print(f"Loading sections from: {input_file}")
    with open(input_file, 'r', encoding='utf-8') as f:
        sections = json.load(f)
    
    print(f"Loaded {len(sections)} sections")
    
    # Generate samples
    generator = InstructionGenerator()
    samples = generator.generate_all(sections)
    
    print(f"\nGenerated {len(samples)} instruction samples")
    
    # Split into train/validation
    split_idx = int(len(samples) * args.train_split)
    train_samples = samples[:split_idx]
    val_samples = samples[split_idx:]
    
    print(f"  Training samples: {len(train_samples)}")
    print(f"  Validation samples: {len(val_samples)}")
    
    # Save as JSON
    train_path = output_dir / "train.json"
    val_path = output_dir / "validation.json"
    
    with open(train_path, 'w', encoding='utf-8') as f:
        json.dump([asdict(s) for s in train_samples], f, indent=2, ensure_ascii=False)
    
    with open(val_path, 'w', encoding='utf-8') as f:
        json.dump([asdict(s) for s in val_samples], f, indent=2, ensure_ascii=False)
    
    print(f"\nDataset saved to:")
    print(f"  Training: {train_path}")
    print(f"  Validation: {val_path}")
    
    # Also save in Hugging Face format (JSONL)
    train_jsonl = output_dir / "train.jsonl"
    val_jsonl = output_dir / "validation.jsonl"
    
    with open(train_jsonl, 'w', encoding='utf-8') as f:
        for sample in train_samples:
            f.write(json.dumps(asdict(sample), ensure_ascii=False) + '\n')
    
    with open(val_jsonl, 'w', encoding='utf-8') as f:
        for sample in val_samples:
            f.write(json.dumps(asdict(sample), ensure_ascii=False) + '\n')
    
    print(f"  Training (JSONL): {train_jsonl}")
    print(f"  Validation (JSONL): {val_jsonl}")
    
    # Print sample
    print("\n" + "=" * 60)
    print("Sample instruction:")
    if samples:
        sample = samples[0]
        print(f"\nInstruction: {sample.instruction}")
        print(f"\nContext: {sample.context[:200]}...")
        print(f"\nResponse: {json.dumps(sample.response, indent=2)}")


if __name__ == "__main__":
    main()
