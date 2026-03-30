"""
LawConnect - Model Inference

Handles loading the Gemma 2B model with LoRA adapters and running inference.
"""

import re
import json
from pathlib import Path
from typing import Dict, List, Optional
import torch

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
except ImportError:
    AutoModelForCausalLM = None
    AutoTokenizer = None
    BitsAndBytesConfig = None

try:
    from peft import PeftModel
except ImportError:
    PeftModel = None

from .prompts import LOW_CONFIDENCE_RESPONSE


class LegalModelInference:
    """
    Handles model loading and inference for legal queries.
    """
    
    def __init__(
        self,
        base_model: str = "google/gemma-2b",
        adapter_path: Optional[str] = None,
        use_quantization: bool = True,
        device: str = "auto"
    ):
        """
        Initialize the inference engine.
        
        Args:
            base_model: Base model name or path
            adapter_path: Path to LoRA adapter weights
            use_quantization: Whether to use 4-bit quantization
            device: Device to use ('auto', 'cuda', 'cpu')
        """
        self.base_model_name = base_model
        self.adapter_path = adapter_path
        self.use_quantization = use_quantization
        self.device = device
        
        self.model = None
        self.tokenizer = None
        self._loaded = False
    
    def load(self) -> bool:
        """
        Load the model and tokenizer.
        
        Returns:
            True if loading was successful
        """
        if self._loaded:
            return True
        
        if AutoModelForCausalLM is None:
            raise ImportError("transformers is required. Install with: pip install transformers")
        
        print(f"Loading base model: {self.base_model_name}")
        
        # Determine device
        use_cuda = torch.cuda.is_available()
        actual_device = "cuda" if use_cuda else "cpu"
        
        # Configure quantization (only for CUDA)
        if self.use_quantization and use_cuda:
            try:
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True
                )
                
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.base_model_name,
                    quantization_config=bnb_config,
                    device_map=actual_device,
                    trust_remote_code=True,
                    low_cpu_mem_usage=True
                )
            except Exception as e:
                print(f"Quantized loading failed: {e}, trying without quantization...")
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.base_model_name,
                    device_map=actual_device,
                    torch_dtype=torch.float16,
                    trust_remote_code=True,
                    low_cpu_mem_usage=True
                )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.base_model_name,
                device_map=actual_device if use_cuda else None,
                torch_dtype=torch.float16 if use_cuda else torch.float32,
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )
            if not use_cuda:
                self.model = self.model.to("cpu")
        
        # Load tokenizer first (from base model)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_name,
            trust_remote_code=True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load LoRA adapter if available
        if self.adapter_path and Path(self.adapter_path).exists():
            print(f"Loading LoRA adapter: {self.adapter_path}")
            if PeftModel is None:
                raise ImportError("peft is required. Install with: pip install peft")
            try:
                # Try loading with safe_serialization disabled for compatibility
                self.model = PeftModel.from_pretrained(
                    self.model, 
                    self.adapter_path,
                    is_trainable=False
                )
                print("LoRA adapter loaded successfully!")
            except Exception as e:
                print(f"Warning: Could not load LoRA adapter: {e}")
                print("Continuing with base model only...")
        
        # Set to evaluation mode
        self.model.eval()
        
        self._loaded = True
        print("Model loaded successfully!")
        return True
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True
    ) -> str:
        """
        Generate a response from the model.
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling probability
            do_sample: Whether to use sampling
        
        Returns:
            Generated text
        """
        if not self._loaded:
            self.load()
        
        # Tokenize input
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.model.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract model's response (after the prompt)
        if "<start_of_turn>model" in response:
            response = response.split("<start_of_turn>model")[-1]
        if "<end_of_turn>" in response:
            response = response.split("<end_of_turn>")[0]
        
        return response.strip()
    
    def parse_response(self, raw_response: str) -> Dict:
        """
        Parse the model's response into structured format.
        
        Args:
            raw_response: Raw model output
        
        Returns:
            Structured response dict
        """
        result = {
            "answer": "",
            "relevant_law": [],
            "explanation": "",
            "exceptions": None,
            "disclaimer": "For informational purposes only. Consult a qualified lawyer.",
            "confidence": 0.5
        }
        
        # Parse each section
        sections = {
            "answer": r"Answer:\s*(.*?)(?=Relevant Law|Explanation|Exceptions|Disclaimer|$)",
            "relevant_law": r"Relevant Law[^:]*:\s*(.*?)(?=Explanation|Exceptions|Disclaimer|$)",
            "explanation": r"Explanation:\s*(.*?)(?=Exceptions|Disclaimer|$)",
            "exceptions": r"Exceptions[^:]*:\s*(.*?)(?=Disclaimer|$)",
            "disclaimer": r"Disclaimer:\s*(.*?)$"
        }
        
        for key, pattern in sections.items():
            match = re.search(pattern, raw_response, re.IGNORECASE | re.DOTALL)
            if match:
                value = match.group(1).strip()
                if key == "relevant_law":
                    # Parse as list
                    laws = re.split(r'[,;\n]', value)
                    result[key] = [law.strip() for law in laws if law.strip()]
                else:
                    result[key] = value
        
        # Calculate confidence based on response quality
        confidence = 0.5
        if result["answer"] and len(result["answer"]) > 20:
            confidence += 0.2
        if result["relevant_law"]:
            confidence += 0.2
        if result["explanation"] and len(result["explanation"]) > 50:
            confidence += 0.1
        
        # Reduce confidence if answer indicates uncertainty
        uncertainty_phrases = [
            "cannot answer", "not in the context", "unable to determine",
            "consult a lawyer", "seek professional", "not clear"
        ]
        for phrase in uncertainty_phrases:
            if phrase.lower() in result["answer"].lower():
                confidence = min(confidence, 0.3)
                break
        
        result["confidence"] = min(confidence, 1.0)
        
        return result
    
    def query(
        self,
        prompt: str,
        max_new_tokens: int = 512
    ) -> Dict:
        """
        Run a complete query with response parsing.
        
        Args:
            prompt: The grounded prompt from RAG pipeline
            max_new_tokens: Maximum tokens to generate
        
        Returns:
            Structured response dictionary
        """
        try:
            raw_response = self.generate(prompt, max_new_tokens=max_new_tokens)
            parsed = self.parse_response(raw_response)
            return parsed
        except Exception as e:
            print(f"Inference error: {e}")
            return self.parse_response(LOW_CONFIDENCE_RESPONSE)
    
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._loaded
    
    def get_device(self) -> str:
        """Get the device the model is on."""
        if self.model is not None:
            return str(self.model.device)
        return "not loaded"


# Singleton instance
_inference_engine = None


def get_inference_engine(
    base_model: str = "google/gemma-2b",
    adapter_path: Optional[str] = None
) -> LegalModelInference:
    """
    Get or create the inference engine singleton.
    
    Args:
        base_model: Base model name
        adapter_path: Path to LoRA adapter
    
    Returns:
        LegalModelInference instance
    """
    global _inference_engine
    
    if _inference_engine is None:
        _inference_engine = LegalModelInference(
            base_model=base_model,
            adapter_path=adapter_path
        )
    
    return _inference_engine
