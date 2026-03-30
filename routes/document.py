"""
LawConnect - Document Analysis Routes
"""
import os
from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from werkzeug.utils import secure_filename
from models import db, Document

document_bp = Blueprint('document', __name__, url_prefix='/document')


def allowed_file(filename):
    """Check if file extension is allowed."""
    allowed = current_app.config.get('ALLOWED_EXTENSIONS', {'pdf', 'doc', 'docx', 'txt'})
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed


def extract_text_from_file(file_path: str) -> str:
    """Extract text from uploaded document."""
    ext = file_path.rsplit('.', 1)[1].lower()
    
    if ext == 'pdf':
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(file_path)
            text = ""
            for page in doc:
                text += page.get_text()
            doc.close()
            return text
        except Exception as e:
            print(f"PDF extraction error: {e}")
            return ""
    
    elif ext == 'txt':
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    
    return ""


@document_bp.route('/analyze', methods=['POST'])
@jwt_required()
def analyze_document():
    """Analyze an uploaded legal document."""
    user_id = int(get_jwt_identity())
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'File type not allowed'}), 400
    
    # Save file
    filename = secure_filename(file.filename)
    upload_folder = current_app.config.get('UPLOAD_FOLDER', 'uploads')
    os.makedirs(upload_folder, exist_ok=True)
    
    file_path = os.path.join(upload_folder, f"{user_id}_{filename}")
    file.save(file_path)
    
    # Extract text
    text = extract_text_from_file(file_path)
    
    if not text:
        return jsonify({'error': 'Could not extract text from document'}), 400
    
    try:
        # Import AI components
        from routes.consultation import rag_pipeline, inference_engine
        from model_server.prompts import create_document_analysis_prompt
        
        # Analyze document
        if inference_engine and inference_engine.is_loaded():
            prompt = create_document_analysis_prompt(text)
            raw_response = inference_engine.generate(prompt, max_new_tokens=1024)
            
            # Parse response
            analysis_result = parse_document_analysis(raw_response)
        else:
            # Fallback analysis using RAG
            analysis_result = generate_fallback_analysis(text, rag_pipeline)
        
        # Save to database
        document = Document(
            user_id=user_id,
            filename=filename,
            file_path=file_path,
            file_type=filename.rsplit('.', 1)[1].lower() if '.' in filename else 'unknown',
            analysis_result=analysis_result
        )
        db.session.add(document)
        db.session.commit()
        
        return jsonify({
            'id': document.id,
            'filename': filename,
            'analysis': analysis_result
        }), 200
        
    except Exception as e:
        print(f"Document analysis error: {e}")
        return jsonify({
            'error': 'Analysis failed',
            'analysis': {
                'summary': 'Could not analyze document. Please try again.',
                'legal_issues': [],
                'relevant_laws': [],
                'recommendations': ['Consult a qualified lawyer for document review.'],
                'risk_level': 'unknown'
            }
        }), 500


def parse_document_analysis(raw_response: str) -> dict:
    """Parse the model's document analysis response."""
    result = {
        'summary': '',
        'legal_issues': [],
        'relevant_laws': [],
        'recommendations': [],
        'risk_level': 'medium',
        'disclaimer': 'This analysis is for informational purposes only. Please consult a qualified lawyer.'
    }
    
    lines = raw_response.split('\n')
    current_section = None
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        lower_line = line.lower()
        
        if 'summary' in lower_line or 'overview' in lower_line:
            current_section = 'summary'
        elif 'legal issue' in lower_line or 'issues' in lower_line:
            current_section = 'issues'
        elif 'relevant law' in lower_line or 'applicable' in lower_line:
            current_section = 'laws'
        elif 'recommendation' in lower_line or 'suggest' in lower_line:
            current_section = 'recommendations'
        elif 'risk' in lower_line:
            current_section = 'risk'
            if 'high' in lower_line:
                result['risk_level'] = 'high'
            elif 'low' in lower_line:
                result['risk_level'] = 'low'
        else:
            if current_section == 'summary':
                result['summary'] += line + ' '
            elif current_section == 'issues':
                if line.startswith('-') or line.startswith('•') or line.startswith('*'):
                    result['legal_issues'].append(line.lstrip('-•* ').strip())
                elif line and len(result['legal_issues']) == 0:
                    result['legal_issues'].append(line)
            elif current_section == 'laws':
                if line.startswith('-') or line.startswith('•') or line.startswith('*'):
                    result['relevant_laws'].append(line.lstrip('-•* ').strip())
                elif line:
                    result['relevant_laws'].append(line)
            elif current_section == 'recommendations':
                if line.startswith('-') or line.startswith('•') or line.startswith('*'):
                    result['recommendations'].append(line.lstrip('-•* ').strip())
                elif line:
                    result['recommendations'].append(line)
    
    # Clean up
    result['summary'] = result['summary'].strip()
    if not result['summary']:
        result['summary'] = raw_response[:500] if raw_response else 'Analysis could not be generated.'
    
    return result


def generate_fallback_analysis(text: str, rag_pipeline) -> dict:
    """Generate fallback analysis when model is not loaded."""
    result = {
        'summary': f'Document contains approximately {len(text.split())} words.',
        'legal_issues': ['Document analysis requires model loading. Please try again later.'],
        'relevant_laws': [],
        'recommendations': ['Consult a qualified lawyer for comprehensive document review.'],
        'risk_level': 'unknown',
        'disclaimer': 'This is a preliminary analysis. Please consult a qualified lawyer.'
    }
    
    # Try to find relevant laws using RAG
    if rag_pipeline:
        try:
            # Use first 500 chars as query
            query = text[:500]
            sections = rag_pipeline.retrieve(query, top_k=3)
            result['relevant_laws'] = [
                f"{s.get('act', '')} {s.get('section', '')}"
                for s in sections
            ]
        except:
            pass
    
    return result


@document_bp.route('/<int:doc_id>', methods=['GET'])
@jwt_required()
def get_document(doc_id):
    """Get a specific document analysis."""
    user_id = int(get_jwt_identity())
    
    document = Document.query.filter_by(id=doc_id, user_id=user_id).first()
    
    if not document:
        return jsonify({'error': 'Document not found'}), 404
    
    return jsonify(document.to_dict()), 200


@document_bp.route('', methods=['GET'])
@jwt_required()
def get_documents():
    """Get all documents for current user."""
    user_id = int(get_jwt_identity())
    
    documents = Document.query.filter_by(user_id=user_id)\
        .order_by(Document.created_at.desc())\
        .all()
    
    return jsonify({
        'documents': [d.to_dict() for d in documents]
    }), 200
