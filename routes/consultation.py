"""
LawConnect - Consultation Routes (AI Chat)
"""
import os
import requests
from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from werkzeug.utils import secure_filename
from models import db, Consultation

consultation_bp = Blueprint('consultation', __name__, url_prefix='/consultation')
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

from flask import Flask, jsonify, send_from_directory

# These will be initialized when the app starts
rag_pipeline = None
inference_engine = None


def call_external_model_api(api_url: str, query: str, sections: list, history: list = None) -> dict:
    """
    Call external model API (e.g., Colab-hosted model via ngrok).
    
    Args:
        api_url: Base URL of the external API
        query: User's legal query
        sections: Retrieved RAG sections for context
        history: Conversation history (list of {sender, text} dicts)
    
    Returns:
        Parsed response dict or None if failed
    """
    try:
        # Build context from retrieved sections
        context_parts = []
        for s in sections[:5]:
            act = s.get('act', '')
            sec = s.get('section', '')
            content = s.get('content', '')[:500]
            context_parts.append(f"{act} - {sec}: {content}")
        
        context = "\n\n".join(context_parts)
        
        # Build conversation history for multi-turn context
        history_text = ""
        if history and len(history) > 0:
            # Take last 6 messages for context (3 exchanges)
            recent_history = history[-6:] if len(history) > 6 else history
            history_parts = []
            for msg in recent_history:
                sender = msg.get('sender', 'user')
                text = msg.get('text', '')[:500]  # Limit each message
                if sender == 'user':
                    history_parts.append(f"User: {text}")
                else:
                    history_parts.append(f"Assistant: {text}")
            history_text = "\n".join(history_parts)
        
        # Create grounded prompt using Gemma 3 chat format with history
        if history_text:
            prompt = f"""<start_of_turn>user
You are a legal expert specializing in Indian law. Continue this conversation, using the legal context below to answer accurately.

PREVIOUS CONVERSATION:
{history_text}

LEGAL CONTEXT:
{context}

NEW USER QUESTION: {query}

Continue the conversation naturally, referencing previous context when relevant.
<end_of_turn>
<start_of_turn>model
"""
        else:
            prompt = f"""<start_of_turn>user
You are a legal expert specializing in Indian law. Based on the following legal provisions, answer the user's question accurately and helpfully.

LEGAL CONTEXT:
{context}

USER QUESTION: {query}

Please provide a clear, helpful answer about the relevant laws.
<end_of_turn>
<start_of_turn>model
"""

        # Call external API - use /generate for raw response (no parsing that cuts it off)
        response = requests.post(
            f"{api_url.rstrip('/')}/generate",
            json={'prompt': prompt, 'max_new_tokens': 512},
            timeout=60
        )
        
        if response.status_code == 200:
            data = response.json()
            raw_response = data.get('response', '')
            
            # Extract only the model's answer (remove prompt if included)
            # The model output might include the prompt, so we need to extract just the answer
            if '<start_of_turn>model' in raw_response:
                raw_response = raw_response.split('<start_of_turn>model')[-1]
            if '<end_of_turn>' in raw_response:
                raw_response = raw_response.split('<end_of_turn>')[0]
            
            # Clean up any remaining special tokens or extra whitespace
            raw_response = raw_response.strip()
            
            print("External API cleaned response:", raw_response[:200] + "..." if len(raw_response) > 200 else raw_response)
            
            # Build result dict from raw response
            result = {
                'answer': raw_response,
                'relevant_law': [f"{s.get('act', '')} - {s.get('section', '')}" for s in sections[:3] if s.get('act')],
                'explanation': '',
                'exceptions': None,
                'disclaimer': 'For informational purposes only. Consult a qualified lawyer.',
                'confidence': 0.7 if raw_response and len(raw_response) > 50 else 0.3
            }
            
            return result
        else:
            print(f"External API error: {response.status_code} - {response.text}")
            return None
            
    except requests.exceptions.Timeout:
        print("External API timeout - falling back to RAG-only mode")
        return None
    except requests.exceptions.ConnectionError:
        print("External API connection error - falling back to RAG-only mode")
        return None
    except Exception as e:
        print(f"External API error: {e}")
        return None


def init_ai_components(app):
    """Initialize AI components (called from app factory)."""
    global rag_pipeline, inference_engine
    
    from model_server.rag_pipeline import RAGPipeline
    from model_server.inference import LegalModelInference
    
    embeddings_dir = app.config.get('EMBEDDINGS_DIR', 'embeddings')
    adapter_path = app.config.get('ADAPTER_PATH')
    base_model = app.config.get('BASE_MODEL', 'google/gemma-2b')
    
    # Initialize RAG pipeline
    if os.path.exists(embeddings_dir):
        try:
            rag_pipeline = RAGPipeline(embeddings_dir)
            rag_pipeline.load()
            print("RAG pipeline loaded successfully!")
        except Exception as e:
            print(f"Warning: Could not load RAG pipeline: {e}")
    
    # Initialize inference engine
    inference_engine = LegalModelInference(
        base_model=base_model,
        adapter_path=adapter_path if adapter_path and os.path.exists(adapter_path) else None
    )
    
    if app.config.get('LOAD_MODEL_ON_STARTUP'):
        try:
            inference_engine.load()
            print("Model loaded on startup!")
        except Exception as e:
            print(f"Warning: Could not load model: {e}")


@consultation_bp.route('', methods=['POST'])
@jwt_required()
def send_consultation():
    """Process a legal query and return AI response."""
    user_id = int(get_jwt_identity())
    
    # Check if it's a voice message (multipart form)
    if request.content_type and 'multipart/form-data' in request.content_type:
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        
        audio_file = request.files['audio']
        
        try:
            # Transcribe the audio
            from services.voice_transcription import transcribe_audio
            
            transcribed_text, confidence = transcribe_audio(audio_file)
            
            if not transcribed_text:
                return jsonify({
                    'error': 'Could not transcribe audio. Please try again or use text input.',
                    'query': ''
                }), 400
            
            print(f"Transcribed: '{transcribed_text}' (confidence: {confidence:.2f})")
            
            # Use the transcribed text as the query
            query = transcribed_text
            history = []
            is_voice = True
            
        except Exception as e:
            print(f"Voice transcription error: {e}")
            return jsonify({
                'error': f'Voice transcription failed: {str(e)}',
                'query': ''
            }), 500
    else:
        # Text query
        data = request.get_json()
        if not data or not data.get('query'):
            return jsonify({'error': 'Query is required'}), 400
        
        query = data['query']
        history = data.get('history', [])
        is_voice = False
    
    try:
        # Use RAG pipeline to get grounded response
        if rag_pipeline is None:
            return jsonify({
                'error': 'AI system not initialized. Please try again later.',
                'response': 'The AI system is not available. Please consult a qualified lawyer for legal advice.',
                'relevant_laws': [],
                'confidence': 0.0
            }), 503
        
        # Retrieve relevant sections using RAG
        sections = rag_pipeline.retrieve(query, top_k=5)
        
        # Generate response - try external API, then local model, then RAG-only
        result = None
        
        # Option 1: Try external model API (Colab)
        external_api_url = current_app.config.get('EXTERNAL_MODEL_API_URL')
        if external_api_url:
            result = call_external_model_api(external_api_url, query, sections, history)
        
        # Option 2: Try local fine-tuned model
        if result is None and inference_engine and inference_engine.is_loaded():
            prompt, _ = rag_pipeline.create_grounded_prompt(query, top_k=5)
            result = inference_engine.query(prompt)
        
        # Option 3: RAG-only fallback
        if result is None:
            result = generate_rag_response(query, sections)
        
        # Save consultation to database
        consultation = Consultation(
            user_id=user_id,
            query_text=query,
            response=result.get('answer', ''),
            relevant_laws=result.get('relevant_law', []),
            confidence=result.get('confidence', 0.5),
            is_voice=is_voice
        )
        db.session.add(consultation)
        db.session.commit()
        
        response_data = {
            'consultation': {
                'ai_response': result.get('answer', ''),
                'relevant_laws': result.get('relevant_law', []),
                'explanation': result.get('explanation', ''),
                'exceptions': result.get('exceptions'),
                'disclaimer': result.get('disclaimer', 'For informational purposes only. Consult a qualified lawyer.'),
                'confidence': result.get('confidence', 0.5),
                'recommend_lawyer': False,
                'sources': [
                    {
                        'act': s.get('act', ''),
                        'section': s.get('section', ''),
                        'title': s.get('title', ''),
                        'content': s.get('content', '')[:300]
                    }
                    for s in sections[:3]
                ]
            }
        }
        
        # Add transcribed query for voice messages
        if is_voice:
            response_data['query'] = query
        
        return jsonify(response_data), 200
        
    except Exception as e:
        print(f"Consultation error: {e}")
        return jsonify({
            'error': 'An error occurred processing your query',
            'response': 'I apologize, but I encountered an error. Please try again or consult a qualified lawyer.',
            'relevant_laws': [],
            'confidence': 0.0
        }), 500


def generate_fallback_response(query: str, sections: list) -> str:
    """Generate a fallback response when the model is not loaded."""
    if not sections:
        return "I couldn't find relevant legal information for your query. Please consult a qualified lawyer for accurate legal advice."
    
    response_parts = ["Based on Indian law, here's what I found:\n"]
    
    for i, section in enumerate(sections[:3], 1):
        act = section.get('act', 'Unknown Act')
        sec = section.get('section', '')
        title = section.get('title', '')
        content = section.get('content', '')[:200]
        
        response_parts.append(f"{i}. {act} - {sec}: {title}")
        response_parts.append(f"   {content}...\n")
    
    response_parts.append("\nDisclaimer: This information is for educational purposes only. Please consult a qualified lawyer for legal advice specific to your situation.")
    
    return "\n".join(response_parts)


def generate_rag_response(query: str, sections: list) -> dict:
    """
    Generate a structured legal response from RAG-retrieved sections.
    This works WITHOUT a fine-tuned model and provides accurate, grounded answers.
    """
    if not sections:
        return {
            'answer': "I couldn't find relevant legal information for your query. Please consult a qualified lawyer for accurate legal advice.",
            'relevant_law': [],
            'explanation': '',
            'confidence': 0.1,
            'disclaimer': 'For informational purposes only. Consult a qualified lawyer.'
        }
    
    # Build answer from retrieved sections
    answer_parts = ["Based on Indian law, here's what I found relevant to your query:\n"]
    relevant_laws = []
    
    for i, section in enumerate(sections[:3], 1):
        act = section.get('act', 'Unknown Act')
        sec = section.get('section', '')
        title = section.get('title', '')
        content = section.get('content', '')[:500]
        
        answer_parts.append(f"**{i}. {act} - {sec}**")
        if title:
            answer_parts.append(f"*{title}*")
        answer_parts.append(f"\n{content}\n")
        
        relevant_laws.append({
            'act': act,
            'section': sec,
            'title': title
        })
    
    answer_parts.append("\n---\n**Disclaimer:** This information is for educational purposes only. Please consult a qualified lawyer for legal advice specific to your situation.")
    
    # Calculate confidence based on retrieval scores if available
    confidence = 0.7 if len(sections) >= 3 else 0.5 if len(sections) >= 1 else 0.2
    
    return {
        'answer': "\n".join(answer_parts),
        'relevant_law': relevant_laws,
        'explanation': f"Found {len(sections)} relevant legal provisions matching your query.",
        'confidence': confidence,
        'disclaimer': 'For informational purposes only. Consult a qualified lawyer.'
    }


@consultation_bp.route('', methods=['GET'])
@jwt_required()
def get_consultation_history():
    """Get user's consultation history."""
    user_id = int(get_jwt_identity())
    
    consultations = Consultation.query.filter_by(user_id=user_id)\
        .order_by(Consultation.created_at.desc())\
        .limit(50)\
        .all()
    
    return jsonify({
        'consultations': [c.to_dict() for c in consultations]
    }), 200
