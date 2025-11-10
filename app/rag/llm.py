"""
Language Model integration for the RAG system.
Supports 4B parameter models with quantization and model-agnostic design.
"""

from typing import List, Dict, Any, Optional, Tuple
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    BitsAndBytesConfig,
    pipeline
)
from langchain_core.documents import Document
import warnings
warnings.filterwarnings("ignore")

from app.core.config import config


class LLMManager:
    """Manages language model for RAG generation."""
    
    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or config.model.name
        self.device = config.model.device
        self.use_quantization = config.model.use_quantization
        self.quantization_bits = config.model.quantization_bits
        
        self.tokenizer = None
        self.model = None
        self.pipeline = None
        self.max_length = config.retrieval.max_tokens
        
        # Prompt template for hotel recommendations
        self.prompt_template = self._get_prompt_template()
        
        # Initialize model
        self._initialize_model()
    
    def _get_prompt_template(self) -> str:
        """Get the prompt template for hotel recommendations."""
        return """You are a helpful hotel recommendation assistant. Based on the provided hotel information, give concise and accurate recommendations.

User Query: {query}

Relevant Hotel Information:
{context}

Instructions:
1. Provide up to 3 hotel recommendations that best match the user's requirements
2. For each recommendation, explain WHY it fits the user's needs
3. Include key details like amenities, location, and price category when mentioned
4. Reference the source information provided
5. If the information is insufficient, say so rather than making up details
6. Keep responses concise but informative

Recommendations:"""
    
    def _initialize_model(self):
        """Initialize the language model."""
        try:
            print(f"Loading model: {self.model_name}")
            print(f"Device: {self.device}")
            print(f"Quantization: {self.use_quantization}")
            
            # Configure tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                padding_side="left"
            )
            
            # Set pad token if not present
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Configure model loading
            model_kwargs = {
                "trust_remote_code": True,
                "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
            }
            
            # Add quantization config if enabled
            if self.use_quantization and torch.cuda.is_available():
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True if self.quantization_bits == 4 else False,
                    load_in_8bit=True if self.quantization_bits == 8 else False,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                model_kwargs["quantization_config"] = quantization_config
                model_kwargs["device_map"] = "auto"
            
            # Load model
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **model_kwargs
            )
            
            # Move to device if not using device_map
            if "device_map" not in model_kwargs:
                device = torch.device(self.device if torch.cuda.is_available() and self.device != "cpu" else "cpu")
                self.model = self.model.to(device)
            
            # Create text generation pipeline
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device_map="auto" if self.use_quantization and torch.cuda.is_available() else None,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            )
            
            print("Model loaded successfully")
            
        except Exception as e:
            # Fallback to a smaller model if the specified one fails
            print(f"Error loading {self.model_name}: {e}")
            print("Falling back to microsoft/DialoGPT-small")
            self._initialize_fallback_model()
    
    def _initialize_fallback_model(self):
        """Initialize a fallback model if the primary model fails."""
        try:
            fallback_model = "microsoft/DialoGPT-small"
            
            self.tokenizer = AutoTokenizer.from_pretrained(fallback_model)
            self.model = AutoModelForCausalLM.from_pretrained(
                fallback_model,
                torch_dtype=torch.float32,
                device_map=None
            )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            device = torch.device("cpu")
            self.model = self.model.to(device)
            
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=-1,  # CPU
            )
            
            self.model_name = fallback_model
            print(f"Fallback model {fallback_model} loaded successfully")
            
        except Exception as e:
            raise Exception(f"Failed to load fallback model: {e}")
    
    def _format_context(self, retrieved_docs: List[Tuple[Document, float, Dict[str, Any]]]) -> str:
        """Format retrieved documents into context string."""
        context_parts = []
        
        for i, (doc, score, debug_info) in enumerate(retrieved_docs, 1):
            hotel_name = doc.metadata.get('hotel_name', f'Hotel {i}')
            
            # Build context entry
            context_entry = f"\n{i}. {hotel_name}"
            
            # Add key metadata
            if doc.metadata.get('location'):
                context_entry += f"\n   Location: {doc.metadata['location']}"
            
            if doc.metadata.get('price_category'):
                context_entry += f"\n   Price Category: {doc.metadata['price_category']}"
            
            if doc.metadata.get('amenities'):
                amenities = doc.metadata['amenities'][:3]  # Limit to 3 amenities
                context_entry += f"\n   Amenities: {', '.join(amenities)}"
            
            if doc.metadata.get('features'):
                features = doc.metadata['features'][:3]  # Limit to 3 features
                context_entry += f"\n   Features: {', '.join(features)}"
            
            if doc.metadata.get('rating'):
                context_entry += f"\n   Rating: {doc.metadata['rating']}/5"
            
            # Add document content (truncated)
            content = doc.page_content[:300]
            if len(doc.page_content) > 300:
                content += "..."
            context_entry += f"\n   Details: {content}\n"
            
            context_parts.append(context_entry)
        
        return "\n".join(context_parts)
    
    def generate_response(
        self, 
        query: str, 
        retrieved_docs: List[Tuple[Document, float, Dict[str, Any]]], 
        temperature: float = None,
        max_length: int = None
    ) -> str:
        """
        Generate response using retrieved documents.
        
        Args:
            query: User query
            retrieved_docs: Retrieved documents with scores and debug info
            temperature: Generation temperature
            max_length: Maximum response length
            
        Returns:
            Generated response string
        """
        if not retrieved_docs:
            return "I don't have any relevant hotel information to answer your query. Please try a different search or check if documents have been ingested."
        
        # Format context
        context = self._format_context(retrieved_docs)
        
        # Create prompt
        prompt = self.prompt_template.format(query=query, context=context)
        
        # Generate response
        temperature = temperature if temperature is not None else config.retrieval.default_temperature
        max_length = max_length or self.max_length
        
        try:
            # Configure generation parameters
            generation_kwargs = {
                "max_new_tokens": max_length,
                "temperature": temperature,
                "do_sample": temperature > 0,
                "pad_token_id": self.tokenizer.eos_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "return_full_text": False,
            }
            
            # Add sampling parameters if temperature > 0
            if temperature > 0:
                generation_kwargs.update({
                    "top_p": 0.9,
                    "top_k": 50,
                })
            
            # Generate response
            outputs = self.pipeline(prompt, **generation_kwargs)
            
            if outputs and len(outputs) > 0:
                response = outputs[0]["generated_text"].strip()
                
                # Clean up the response
                response = self._clean_response(response)
                
                return response
            else:
                return "I'm having trouble generating a response. Please try again."
                
        except Exception as e:
            print(f"Error generating response: {e}")
            return f"I encountered an error while processing your request. Please try again with a simpler query."
    
    def _clean_response(self, response: str) -> str:
        """Clean and format the generated response."""
        # Remove any trailing incomplete sentences
        sentences = response.split('.')
        if len(sentences) > 1 and len(sentences[-1].strip()) < 10:
            response = '.'.join(sentences[:-1]) + '.'
        
        # Ensure proper formatting
        response = response.strip()
        
        return response
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        device_info = "unknown"
        if self.model is not None:
            if hasattr(self.model, 'device'):
                device_info = str(self.model.device)
            else:
                device_info = str(next(self.model.parameters()).device) if list(self.model.parameters()) else "unknown"
        
        return {
            "name": self.model_name,
            "type": config.model.type,
            "device": device_info,
            "quantized": self.use_quantization,
            "quantization_bits": self.quantization_bits if self.use_quantization else None,
            "max_tokens": self.max_length,
            "status": "loaded" if self.model is not None else "not_loaded"
        }


# Global LLM manager instance
llm_manager = None


def get_llm_manager() -> LLMManager:
    """Get or create the global LLM manager instance."""
    global llm_manager
    if llm_manager is None:
        llm_manager = LLMManager()
    return llm_manager