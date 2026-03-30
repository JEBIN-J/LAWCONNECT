"""
LawConnect - Knowledge Base Routes
"""
from flask import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required, get_jwt_identity
from models import db, User, KnowledgeBase

knowledge_bp = Blueprint('knowledge-base', __name__, url_prefix='/knowledge-base')


@knowledge_bp.route('', methods=['GET'])
@jwt_required()
def search_knowledge_base():
    """Search the knowledge base."""
    query = request.args.get('q', '')
    category = request.args.get('category')
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 20, type=int)
    
    search_query = KnowledgeBase.query
    
    if query:
        search_query = search_query.filter(
            db.or_(
                KnowledgeBase.title.ilike(f'%{query}%'),
                KnowledgeBase.content.ilike(f'%{query}%'),
                KnowledgeBase.act_name.ilike(f'%{query}%'),
                KnowledgeBase.section.ilike(f'%{query}%')
            )
        )
    
    if category:
        search_query = search_query.filter_by(category=category)
    
    results = search_query.order_by(KnowledgeBase.created_at.desc())\
        .paginate(page=page, per_page=per_page, error_out=False)
    
    return jsonify({
        'results': [r.to_dict() for r in results.items],
        'total': results.total,
        'pages': results.pages,
        'current_page': page
    }), 200


@knowledge_bp.route('/<int:article_id>', methods=['GET'])
@jwt_required()
def get_article(article_id):
    """Get a specific knowledge base article."""
    article = KnowledgeBase.query.get(article_id)
    
    if not article:
        return jsonify({'error': 'Article not found'}), 404
    
    return jsonify(article.to_dict()), 200


@knowledge_bp.route('/categories', methods=['GET'])
@jwt_required()
def get_categories():
    """Get all knowledge base categories."""
    categories = db.session.query(KnowledgeBase.category)\
        .distinct()\
        .filter(KnowledgeBase.category.isnot(None))\
        .all()
    
    return jsonify({
        'categories': [c[0] for c in categories if c[0]]
    }), 200


# Admin-only routes for managing knowledge base
@knowledge_bp.route('', methods=['POST'])
@jwt_required()
def create_article():
    """Create a new knowledge base article (admin only)."""
    user_id = int(get_jwt_identity())
    user = User.query.get(user_id)
    
    if not user or user.role != 'admin':
        return jsonify({'error': 'Admin access required'}), 403
    
    data = request.get_json()
    
    if not data or not data.get('title') or not data.get('content'):
        return jsonify({'error': 'Title and content are required'}), 400
    
    article = KnowledgeBase(
        title=data['title'],
        content=data['content'],
        category=data.get('category'),
        tags=data.get('tags', []),
        act_name=data.get('act_name'),
        section=data.get('section'),
        created_by=user_id
    )
    
    db.session.add(article)
    db.session.commit()
    
    return jsonify(article.to_dict()), 201


@knowledge_bp.route('/<int:article_id>', methods=['PUT'])
@jwt_required()
def update_article(article_id):
    """Update a knowledge base article (admin only)."""
    user_id = int(get_jwt_identity())
    user = User.query.get(user_id)
    
    if not user or user.role != 'admin':
        return jsonify({'error': 'Admin access required'}), 403
    
    article = KnowledgeBase.query.get(article_id)
    
    if not article:
        return jsonify({'error': 'Article not found'}), 404
    
    data = request.get_json()
    
    if 'title' in data:
        article.title = data['title']
    if 'content' in data:
        article.content = data['content']
    if 'category' in data:
        article.category = data['category']
    if 'tags' in data:
        article.tags = data['tags']
    if 'act_name' in data:
        article.act_name = data['act_name']
    if 'section' in data:
        article.section = data['section']
    
    db.session.commit()
    
    return jsonify(article.to_dict()), 200


@knowledge_bp.route('/<int:article_id>', methods=['DELETE'])
@jwt_required()
def delete_article(article_id):
    """Delete a knowledge base article (admin only)."""
    user_id = int(get_jwt_identity())
    user = User.query.get(user_id)
    
    if not user or user.role != 'admin':
        return jsonify({'error': 'Admin access required'}), 403
    
    article = KnowledgeBase.query.get(article_id)
    
    if not article:
        return jsonify({'error': 'Article not found'}), 404
    
    db.session.delete(article)
    db.session.commit()
    
    return jsonify({'message': 'Article deleted successfully'}), 200
