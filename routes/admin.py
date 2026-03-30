"""
LawConnect - Admin Routes
"""
from flask import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required, get_jwt_identity
from sqlalchemy import func
from datetime import datetime, timedelta
from models import db, User, LawyerProfile, Consultation, Document, Booking

admin_bp = Blueprint('admin', __name__, url_prefix='/admin')


def admin_required(f):
    """Decorator to require admin role."""
    from functools import wraps
    
    @wraps(f)
    @jwt_required()
    def decorated_function(*args, **kwargs):
        user_id = int(get_jwt_identity())
        user = User.query.get(user_id)
        
        if not user or user.role != 'admin':
            return jsonify({'error': 'Admin access required'}), 403
        
        return f(*args, **kwargs)
    
    return decorated_function


@admin_bp.route('/stats', methods=['GET'])
@admin_required
def get_admin_stats():
    """Get admin dashboard statistics."""
    
    # User counts
    total_users = User.query.filter_by(role='user').count()
    total_lawyers = User.query.filter_by(role='lawyer').count()
    pending_lawyers = User.query.filter_by(role='lawyer', status='pending').count()
    
    # Consultation stats
    total_consultations = Consultation.query.count()
    today = datetime.utcnow().date()
    consultations_today = Consultation.query.filter(
        func.date(Consultation.created_at) == today
    ).count()
    
    # Weekly stats
    week_ago = datetime.utcnow() - timedelta(days=7)
    consultations_week = Consultation.query.filter(
        Consultation.created_at >= week_ago
    ).count()
    
    # Document analysis stats
    total_documents = Document.query.count()
    
    # Booking stats
    total_bookings = Booking.query.count()
    pending_bookings = Booking.query.filter_by(status='pending').count()
    
    return jsonify({
        'users': {
            'total': total_users,
            'active': User.query.filter_by(role='user', status='active').count(),
        },
        'lawyers': {
            'total': total_lawyers,
            'verified': LawyerProfile.query.filter_by(is_verified=True).count(),
            'pending': pending_lawyers,
        },
        'consultations': {
            'total': total_consultations,
            'today': consultations_today,
            'this_week': consultations_week,
        },
        'documents': {
            'total': total_documents,
        },
        'bookings': {
            'total': total_bookings,
            'pending': pending_bookings,
        }
    }), 200


@admin_bp.route('/pending-lawyers', methods=['GET'])
@admin_required
def get_pending_lawyers():
    """Get list of pending lawyer verifications."""
    
    pending_users = User.query.filter_by(role='lawyer', status='pending').all()
    
    result = []
    for user in pending_users:
        data = user.to_dict()
        if user.lawyer_profile:
            data['lawyer_profile'] = user.lawyer_profile.to_dict()
        result.append(data)
    
    return jsonify({
        'pending_lawyers': result
    }), 200


@admin_bp.route('/verify-lawyer/<int:user_id>', methods=['POST'])
@admin_required
def verify_lawyer(user_id):
    """Verify a lawyer."""
    
    user = User.query.get(user_id)
    
    if not user:
        return jsonify({'error': 'User not found'}), 404
    
    if user.role != 'lawyer':
        return jsonify({'error': 'User is not a lawyer'}), 400
    
    # Update user status
    user.status = 'active'
    
    # Update lawyer profile
    if user.lawyer_profile:
        user.lawyer_profile.is_verified = True
        user.lawyer_profile.verified_at = datetime.utcnow()
    
    db.session.commit()
    
    return jsonify({
        'message': 'Lawyer verified successfully',
        'user': user.to_dict()
    }), 200


@admin_bp.route('/reject-lawyer/<int:user_id>', methods=['DELETE'])
@admin_required
def reject_lawyer(user_id):
    """Reject a lawyer application."""
    
    user = User.query.get(user_id)
    
    if not user:
        return jsonify({'error': 'User not found'}), 404
    
    if user.role != 'lawyer':
        return jsonify({'error': 'User is not a lawyer'}), 400
    
    # Update status to rejected
    user.status = 'rejected'
    
    db.session.commit()
    
    return jsonify({
        'message': 'Lawyer application rejected'
    }), 200


@admin_bp.route('/users', methods=['GET'])
@admin_required
def get_all_users():
    """Get all users with optional filtering."""
    
    role = request.args.get('role')
    status = request.args.get('status')
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 20, type=int)
    
    query = User.query
    
    if role:
        query = query.filter_by(role=role)
    
    if status:
        query = query.filter_by(status=status)
    
    users = query.order_by(User.created_at.desc())\
        .paginate(page=page, per_page=per_page, error_out=False)
    
    result = []
    for user in users.items:
        data = user.to_dict()
        if user.role == 'lawyer' and user.lawyer_profile:
            data['lawyer_profile'] = user.lawyer_profile.to_dict()
        result.append(data)
    
    return jsonify({
        'users': result,
        'total': users.total,
        'pages': users.pages,
        'current_page': page
    }), 200


@admin_bp.route('/users/<int:user_id>', methods=['PUT'])
@admin_required
def update_user_status(user_id):
    """Update user status."""
    
    user = User.query.get(user_id)
    
    if not user:
        return jsonify({'error': 'User not found'}), 404
    
    data = request.get_json()
    
    if 'status' in data:
        if data['status'] not in ['active', 'suspended', 'pending']:
            return jsonify({'error': 'Invalid status'}), 400
        user.status = data['status']
    
    if 'role' in data:
        if data['role'] not in ['user', 'lawyer', 'admin']:
            return jsonify({'error': 'Invalid role'}), 400
        user.role = data['role']
    
    db.session.commit()
    
    return jsonify(user.to_dict()), 200


@admin_bp.route('/users/<int:user_id>', methods=['DELETE'])
@admin_required
def delete_user(user_id):
    """Delete a user."""
    
    user = User.query.get(user_id)
    
    if not user:
        return jsonify({'error': 'User not found'}), 404
    
    # Don't allow deleting admins
    if user.role == 'admin':
        return jsonify({'error': 'Cannot delete admin users'}), 403
    
    db.session.delete(user)
    db.session.commit()
    
    return jsonify({'message': 'User deleted successfully'}), 200
