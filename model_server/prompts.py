"""
LawConnect - Prompt Templates

Defines prompt templates for the RAG pipeline and model inference.
"""

# System prompt for legal assistant
SYSTEM_PROMPT = """You are LawConnect, an AI-powered Indian legal assistant. Your role is to provide accurate, helpful information about Indian law based on the context provided.

CRITICAL RULES:
1. Answer ONLY based on the provided context
2. If the answer is not in the context, clearly state that you cannot answer
3. Always cite specific Acts and Sections
4. Never make up or guess legal information
5. Always include the disclaimer about consulting a lawyer
"""

# Main query prompt template
QUERY_PROMPT_TEMPLATE = """<start_of_turn>user
{system_prompt}

CONTEXT (Retrieved from Indian Legal Database):
{context}

USER QUESTION: {question}

Respond in the following structured format:
Answer: [Your answer based on the context]
Relevant Law (Act + Section): [List all relevant Acts and Sections]
Explanation: [Detailed explanation in simple terms]
Exceptions (if any): [Any exceptions or special conditions]
Disclaimer: For informational purposes only. Consult a qualified lawyer for legal advice.
<end_of_turn>
<start_of_turn>model
"""

# Low confidence response template
LOW_CONFIDENCE_RESPONSE = """Answer: I cannot provide a definitive answer to this question based on the available legal context.

Relevant Law (Act + Section): Not determinable from available context.

Explanation: The question may require information that is not available in my current knowledge base, or it may be a case-specific query that requires professional legal analysis.

Exceptions (if any): None applicable.

Disclaimer: This is a complex legal matter. Please consult a qualified lawyer who can review your specific situation and provide appropriate legal guidance."""

# Document analysis prompt template
DOCUMENT_ANALYSIS_TEMPLATE = """<start_of_turn>user
{system_prompt}

Analyze the following document and identify:
1. Key legal issues
2. Relevant Indian laws that apply
3. Potential risks or concerns
4. Recommendations

DOCUMENT:
{document_content}

Provide a structured analysis.
<end_of_turn>
<start_of_turn>model
"""

# Context formatting template
CONTEXT_TEMPLATE = """
--- {act} - {section}: {title} ---
{content}
"""


def format_context(sections: list) -> str:
    """
    Format retrieved sections into a context string.
    
    Args:
        sections: List of section dictionaries with 'act', 'section', 'title', 'content'
    
    Returns:
        Formatted context string
    """
    context_parts = []
    
    for section in sections:
        formatted = CONTEXT_TEMPLATE.format(
            act=section.get('act', 'Unknown Act'),
            section=section.get('section', 'Unknown Section'),
            title=section.get('title', ''),
            content=section.get('content', '')
        )
        context_parts.append(formatted.strip())
    
    return "\n\n".join(context_parts)


def create_query_prompt(question: str, context: str) -> str:
    """
    Create a complete query prompt with context.
    
    Args:
        question: User's legal question
        context: Formatted context from retrieved sections
    
    Returns:
        Complete prompt string
    """
    return QUERY_PROMPT_TEMPLATE.format(
        system_prompt=SYSTEM_PROMPT,
        context=context,
        question=question
    )


def create_document_analysis_prompt(document_content: str) -> str:
    """
    Create a document analysis prompt.
    
    Args:
        document_content: The document text to analyze
    
    Returns:
        Complete prompt string
    """
    return DOCUMENT_ANALYSIS_TEMPLATE.format(
        system_prompt=SYSTEM_PROMPT,
        document_content=document_content[:4000]  # Limit document length
    )
