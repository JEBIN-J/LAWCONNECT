"""
LawConnect - Pydantic Schemas

Request and response models for the FastAPI endpoints.
"""

from typing import List, Optional, Dict
from pydantic import BaseModel, Field


# ============================================================
# Request Models
# ============================================================

class QueryRequest(BaseModel):
    """Request model for legal query endpoint."""
    question: str = Field(..., description="The legal question to answer", min_length=5)
    top_k: int = Field(5, description="Number of relevant sections to retrieve", ge=1, le=20)
    include_sources: bool = Field(True, description="Whether to include source sections in response")
    
    class Config:
        json_schema_extra = {
            "example": {
                "question": "What is the punishment for theft under Indian law?",
                "top_k": 5,
                "include_sources": True
            }
        }


class DocumentAnalyzeRequest(BaseModel):
    """Request model for document analysis endpoint."""
    content: str = Field(..., description="The document content to analyze", min_length=10)
    analysis_type: str = Field(
        "general",
        description="Type of analysis: general, contract, criminal, civil"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "content": "This agreement is made between Party A and Party B...",
                "analysis_type": "contract"
            }
        }


# ============================================================
# Response Models
# ============================================================

class SourceSection(BaseModel):
    """A retrieved source section used to answer the query."""
    act: str = Field(..., description="Name of the legal act")
    section: str = Field(..., description="Section number")
    title: str = Field(..., description="Section title")
    content: str = Field(..., description="Section content")
    relevance_score: float = Field(..., description="Relevance score (0-1)")


class QueryResponse(BaseModel):
    """Response model for legal query endpoint."""
    answer: str = Field(..., description="The answer to the legal question")
    relevant_law: List[str] = Field(default_factory=list, description="List of relevant laws/sections")
    explanation: str = Field(..., description="Detailed explanation")
    exceptions: Optional[str] = Field(None, description="Any exceptions or caveats")
    disclaimer: str = Field(
        "This information is for educational purposes only. For legal advice specific to your situation, please consult a qualified lawyer.",
        description="Legal disclaimer"
    )
    confidence: float = Field(..., description="Confidence score (0-1)", ge=0, le=1)
    sources: Optional[List[SourceSection]] = Field(None, description="Source sections used")
    
    class Config:
        json_schema_extra = {
            "example": {
                "answer": "The punishment for theft is imprisonment up to 3 years, or fine, or both.",
                "relevant_law": ["IPC Section 378", "IPC Section 379"],
                "explanation": "Theft is defined under Section 378 IPC as dishonestly taking movable property. The punishment is prescribed under Section 379.",
                "exceptions": "Aggravated forms of theft may attract higher penalties under other sections.",
                "disclaimer": "This information is for educational purposes only. Consult a qualified lawyer.",
                "confidence": 0.85,
                "sources": []
            }
        }


class DocumentAnalysisResponse(BaseModel):
    """Response model for document analysis endpoint."""
    summary: str = Field(..., description="Summary of the document")
    legal_issues: List[str] = Field(default_factory=list, description="Identified legal issues")
    relevant_laws: List[str] = Field(default_factory=list, description="Relevant laws that apply")
    recommendations: List[str] = Field(default_factory=list, description="Recommendations")
    risk_level: str = Field(..., description="Risk assessment: low, medium, high")
    disclaimer: str = Field(
        "This analysis is for informational purposes only. Please consult a qualified lawyer.",
        description="Legal disclaimer"
    )


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether the model is loaded")
    index_loaded: bool = Field(..., description="Whether the vector index is loaded")
    total_sections: int = Field(..., description="Total sections in the index")
    version: str = Field(..., description="API version")


class ErrorResponse(BaseModel):
    """Response model for errors."""
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    code: str = Field(..., description="Error code")
