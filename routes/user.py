"""
LawConnect - User Routes
"""
from flask import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required, get_jwt_identity
from models import db, User, Consultation, Document, Booking

user_bp = Blueprint('user', __name__, url_prefix='/user')


@user_bp.route('/stats', methods=['GET'])
@jwt_required()
def get_user_stats():
    """Get user statistics."""
    user_id = int(get_jwt_identity())
    
    # Consultation stats
    total_consultations = Consultation.query.filter_by(user_id=user_id).count()
    
    # Document stats
    total_documents = Document.query.filter_by(user_id=user_id).count()
    
    # Booking stats
    total_bookings = Booking.query.filter_by(user_id=user_id).count()
    pending_bookings = Booking.query.filter_by(user_id=user_id, status='pending').count()
    
    # Last activity
    last_consultation = Consultation.query.filter_by(user_id=user_id)\
        .order_by(Consultation.created_at.desc()).first()
    
    return jsonify({
        'consultations': {
            'total': total_consultations,
        },
        'documents': {
            'total': total_documents,
        },
        'bookings': {
            'total': total_bookings,
            'pending': pending_bookings,
        },
        'last_activity': last_consultation.created_at.isoformat() if last_consultation else None
    }), 200


@user_bp.route('/bookings', methods=['GET'])
@jwt_required()
def get_user_bookings():
    """Get user's bookings."""
    user_id = int(get_jwt_identity())
    
    status = request.args.get('status')
    
    query = Booking.query.filter_by(user_id=user_id)
    
    if status:
        query = query.filter_by(status=status)
    
    bookings = query.order_by(Booking.date.desc()).all()
    
    result = []
    for booking in bookings:
        data = booking.to_dict()
        # Include lawyer info
        if booking.lawyer_profile:
            data['lawyer'] = booking.lawyer_profile.to_dict()
        result.append(data)
    
    return jsonify({
        'bookings': result
    }), 200


@user_bp.route('/bookings', methods=['POST'])
@jwt_required()
def create_booking():
    """Create a new booking."""
    user_id = int(get_jwt_identity())
    
    data = request.get_json()
    
    if not data:
        return jsonify({'error': 'No data provided'}), 400
    
    required_fields = ['lawyer_id', 'date', 'time_slot']
    for field in required_fields:
        if field not in data:
            return jsonify({'error': f'Missing required field: {field}'}), 400
    
    booking = Booking(
        user_id=user_id,
        lawyer_id=data['lawyer_id'],
        date=data['date'],
        time_slot=data['time_slot'],
        notes=data.get('notes'),
        status='pending'
    )
    
    db.session.add(booking)
    db.session.commit()
    
    return jsonify(booking.to_dict()), 201


@user_bp.route('/bookings/<int:booking_id>', methods=['DELETE'])
@jwt_required()
def cancel_booking(booking_id):
    """Cancel a booking."""
    user_id = int(get_jwt_identity())
    
    booking = Booking.query.filter_by(id=booking_id, user_id=user_id).first()
    
    if not booking:
        return jsonify({'error': 'Booking not found'}), 404
    
    if booking.status == 'completed':
        return jsonify({'error': 'Cannot cancel completed booking'}), 400
    
    booking.status = 'cancelled'
    db.session.commit()
    
    return jsonify({'message': 'Booking cancelled successfully'}), 200
