"""
LawConnect - FastAPI Application

Main application entry point for the legal AI inference server.
"""

import os
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .schemas import (
    QueryRequest, QueryResponse, SourceSection,
    DocumentAnalyzeRequest, DocumentAnalysisResponse,
    HealthResponse, ErrorResponse
)
from .rag_pipeline import RAGPipeline
from .inference import LegalModelInference
from .prompts import create_document_analysis_prompt

# Configuration from environment variables
BASE_MODEL = os.getenv("LAWCONNECT_BASE_MODEL", "google/gemma-2b")
ADAPTER_PATH = os.getenv("LAWCONNECT_ADAPTER_PATH", "training/adapters/final_adapter")
EMBEDDINGS_DIR = os.getenv("LAWCONNECT_EMBEDDINGS_DIR", "embeddings")
LOAD_MODEL_ON_STARTUP = os.getenv("LAWCONNECT_LOAD_MODEL", "false").lower() == "true"

# Global instances
rag_pipeline: Optional[RAGPipeline] = None
inference_engine: Optional[LegalModelInference] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.
    Loads models on startup if configured.
    """
    global rag_pipeline, inference_engine
    
    # Initialize RAG pipeline
    print("Initializing RAG pipeline...")
    embeddings_path = Path(__file__).parent.parent / EMBEDDINGS_DIR
    if embeddings_path.exists():
        try:
            rag_pipeline = RAGPipeline(str(embeddings_path))
            rag_pipeline.load()
            print("RAG pipeline loaded successfully!")
        except Exception as e:
            print(f"Warning: Could not load RAG pipeline: {e}")
            rag_pipeline = None
    else:
        print(f"Warning: Embeddings directory not found: {embeddings_path}")
        print("Run the embedding generator first to create the vector index.")
    
    # Initialize inference engine
    adapter_full_path = Path(__file__).parent.parent / ADAPTER_PATH
    adapter_path = str(adapter_full_path) if adapter_full_path.exists() else None
    
    inference_engine = LegalModelInference(
        base_model=BASE_MODEL,
        adapter_path=adapter_path
    )
    
    # Load model on startup if configured
    if LOAD_MODEL_ON_STARTUP:
        print("Loading model on startup (this may take a few minutes)...")
        try:
            inference_engine.load()
        except Exception as e:
            print(f"Warning: Could not load model: {e}")
    else:
        print("Model will be loaded on first request.")
    
    yield
    
    # Cleanup
    print("Shutting down...")


# Create FastAPI application
app = FastAPI(
    title="LawConnect API",
    description="AI-powered Indian legal assistant with RAG and fine-tuned Gemma 2B",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Endpoints
# ============================================================

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    Check the health status of the service.
    Returns status of model and index loading.
    """
    global rag_pipeline, inference_engine
    
    rag_stats = rag_pipeline.get_stats() if rag_pipeline else {"loaded": False, "total_sections": 0}
    
    return HealthResponse(
        status="healthy",
        model_loaded=inference_engine.is_loaded() if inference_engine else False,
        index_loaded=rag_stats.get("loaded", False),
        total_sections=rag_stats.get("total_sections", 0),
        version="1.0.0"
    )


@app.post(
    "/query",
    response_model=QueryResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    tags=["Legal Queries"]
)
async def query_legal(request: QueryRequest):
    """
    Answer a legal question using RAG pipeline.
    
    The system:
    1. Retrieves relevant legal sections from the vector database
    2. Constructs a grounded prompt with the retrieved context
    3. Generates an answer using the fine-tuned Gemma 2B model
    4. Returns a structured response with citations
    """
    global rag_pipeline, inference_engine
    
    # Check RAG pipeline
    if rag_pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG pipeline not initialized. Please run the embedding generator."
        )
    
    try:
        # Create grounded prompt with retrieved sections
        prompt, sections = rag_pipeline.create_grounded_prompt(
            query=request.question,
            top_k=request.top_k
        )
        
        # Load model if not loaded
        if not inference_engine.is_loaded():
            print("Loading model for first request...")
            inference_engine.load()
        
        # Generate response
        result = inference_engine.query(prompt)
        
        # Build source sections if requested
        sources = None
        if request.include_sources and sections:
            sources = [
                SourceSection(
                    act=s.get('act', ''),
                    section=s.get('section', ''),
                    title=s.get('title', ''),
                    content=s.get('content', '')[:500],  # Limit content length
                    relevance_score=s.get('score', 0.0)
                )
                for s in sections
            ]
        
        return QueryResponse(
            answer=result.get('answer', ''),
            relevant_law=result.get('relevant_law', []),
            explanation=result.get('explanation', ''),
            exceptions=result.get('exceptions'),
            disclaimer=result.get('disclaimer', 'For informational purposes only. Consult a qualified lawyer.'),
            confidence=result.get('confidence', 0.5),
            sources=sources
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query processing failed: {str(e)}"
        )


@app.post(
    "/document/analyze",
    response_model=DocumentAnalysisResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    tags=["Document Analysis"]
)
async def analyze_document(request: DocumentAnalyzeRequest):
    """
    Analyze a legal document and identify key issues.
    
    The system:
    1. Processes the document content
    2. Identifies relevant legal provisions
    3. Highlights potential issues and risks
    4. Provides recommendations
    """
    global inference_engine
    
    try:
        # Load model if not loaded
        if not inference_engine.is_loaded():
            print("Loading model for document analysis...")
            inference_engine.load()
        
        # Create analysis prompt
        prompt = create_document_analysis_prompt(request.content)
        
        # Generate analysis
        raw_response = inference_engine.generate(prompt, max_new_tokens=1024)
        
        # Parse analysis (simplified parsing for document analysis)
        # In a production system, you'd want more robust parsing
        lines = raw_response.split('\n')
        
        summary = ""
        legal_issues = []
        relevant_laws = []
        recommendations = []
        risk_level = "medium"
        
        current_section = None
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            if "summary" in line.lower() or "overview" in line.lower():
                current_section = "summary"
            elif "legal issue" in line.lower() or "issues" in line.lower():
                current_section = "issues"
            elif "relevant law" in line.lower() or "applicable" in line.lower():
                current_section = "laws"
            elif "recommendation" in line.lower() or "suggest" in line.lower():
                current_section = "recommendations"
            elif "risk" in line.lower():
                current_section = "risk"
                if "high" in line.lower():
                    risk_level = "high"
                elif "low" in line.lower():
                    risk_level = "low"
            else:
                if current_section == "summary":
                    summary += line + " "
                elif current_section == "issues":
                    if line.startswith('-') or line.startswith('•'):
                        legal_issues.append(line.lstrip('-•').strip())
                    elif line and len(legal_issues) == 0:
                        legal_issues.append(line)
                elif current_section == "laws":
                    if line.startswith('-') or line.startswith('•'):
                        relevant_laws.append(line.lstrip('-•').strip())
                    elif line:
                        relevant_laws.append(line)
                elif current_section == "recommendations":
                    if line.startswith('-') or line.startswith('•'):
                        recommendations.append(line.lstrip('-•').strip())
                    elif line:
                        recommendations.append(line)
        
        # Fallback if parsing fails
        if not summary:
            summary = raw_response[:500] if raw_response else "Analysis could not be generated."
        
        return DocumentAnalysisResponse(
            summary=summary.strip(),
            legal_issues=legal_issues[:10],  # Limit to 10 issues
            relevant_laws=relevant_laws[:10],
            recommendations=recommendations[:5],
            risk_level=risk_level,
            disclaimer="This analysis is for informational purposes only. Please consult a qualified lawyer."
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document analysis failed: {str(e)}"
        )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler for unhandled errors."""
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "detail": str(exc),
            "code": "INTERNAL_ERROR"
        }
    )


# ============================================================
# Main Entry Point
# ============================================================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "model_server.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
