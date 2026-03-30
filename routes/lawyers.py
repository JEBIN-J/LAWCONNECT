"""
LawConnect - Lawyer Routes
"""
from flask import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required, get_jwt_identity
from sqlalchemy import or_
from models import db, User, LawyerProfile, Booking, CasePortfolio

lawyers_bp = Blueprint('lawyers', __name__, url_prefix='/lawyers')


@lawyers_bp.route('/recommend', methods=['GET'])
@jwt_required()
def recommend_lawyers():
    """Search and recommend lawyers based on criteria."""
    location = request.args.get('location')
    specialization = request.args.get('specialization')
    
    # Base query - only verified lawyers
    query = LawyerProfile.query.filter_by(is_verified=True)
    
    # Join with User to get active lawyers only
    query = query.join(User).filter(User.status == 'active')
    
    # Filter by location
    if location:
        query = query.filter(LawyerProfile.location.ilike(f'%{location}%'))
    
    # Filter by specialization
    if specialization:
        # JSON contains query for specializations
        query = query.filter(
            LawyerProfile.specializations.contains([specialization])
        )
    
    # Order by rating and total reviews
    lawyers = query.order_by(
        LawyerProfile.rating.desc(),
        LawyerProfile.total_reviews.desc()
    ).limit(20).all()
    
    return jsonify({
        'lawyers': [l.to_dict() for l in lawyers]
    }), 200


@lawyers_bp.route('/<int:lawyer_id>', methods=['GET'])
@jwt_required()
def get_lawyer_profile(lawyer_id):
    """Get detailed lawyer profile."""
    lawyer = LawyerProfile.query.get(lawyer_id)
    
    if not lawyer:
        return jsonify({'error': 'Lawyer not found'}), 404
    
    return jsonify(lawyer.to_dict()), 200


@lawyers_bp.route('/<int:lawyer_id>', methods=['PUT'])
@jwt_required()
def update_lawyer_profile(lawyer_id):
    """Update lawyer profile (for the lawyer themselves)."""
    user_id = int(get_jwt_identity())
    
    lawyer = LawyerProfile.query.get(lawyer_id)
    
    if not lawyer:
        return jsonify({'error': 'Lawyer profile not found'}), 404
    
    if lawyer.user_id != user_id:
        return jsonify({'error': 'Unauthorized'}), 403
    
    data = request.get_json()
    
    # Update fields
    updatable_fields = [
        'bar_council_id', 'registration_number', 'experience', 'location',
        'bio', 'consultation_fee', 'office_address', 'specializations',
        'education', 'certifications', 'working_hours'
    ]
    
    field_mapping = {
        'barCouncilId': 'bar_council_id',
        'registrationNumber': 'registration_number',
        'consultationFee': 'consultation_fee',
        'officeAddress': 'office_address',
        'workingHours': 'working_hours'
    }
    
    for key, value in data.items():
        # Map camelCase to snake_case
        db_field = field_mapping.get(key, key)
        if db_field in updatable_fields:
            setattr(lawyer, db_field, value)
    
    db.session.commit()
    
    return jsonify(lawyer.to_dict()), 200


@lawyers_bp.route('/<int:lawyer_id>/upload-image', methods=['POST'])
@jwt_required()
def upload_lawyer_image(lawyer_id):
    """Upload profile image for lawyer."""
    import os
    from flask import current_app
    from werkzeug.utils import secure_filename
    
    user_id = int(get_jwt_identity())
    
    lawyer = LawyerProfile.query.get(lawyer_id)
    
    if not lawyer:
        return jsonify({'error': 'Lawyer profile not found'}), 404
    
    if lawyer.user_id != user_id:
        return jsonify({'error': 'Unauthorized'}), 403
    
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    image = request.files['image']
    
    if image.filename == '':
        return jsonify({'error': 'No image selected'}), 400
    
    # Check file extension
    allowed_extensions = {'png', 'jpg', 'jpeg', 'gif'}
    if '.' not in image.filename or \
       image.filename.rsplit('.', 1)[1].lower() not in allowed_extensions:
        return jsonify({'error': 'Invalid image format'}), 400
    
    # Save image
    filename = secure_filename(f"lawyer_{lawyer_id}_{image.filename}")
    upload_folder = os.path.join(current_app.config.get('UPLOAD_FOLDER', 'uploads'), 'profiles')
    os.makedirs(upload_folder, exist_ok=True)
    
    file_path = os.path.join(upload_folder, filename)
    image.save(file_path)
    
    # Update user profile image
    user = User.query.get(lawyer.user_id)
    user.profile_image = f"/uploads/profiles/{filename}"
    db.session.commit()
    
    return jsonify({
        'imageUrl': user.profile_image
    }), 200


# Lawyer Dashboard Routes
lawyer_bp = Blueprint('lawyer', __name__, url_prefix='/lawyer')


@lawyer_bp.route('/stats', methods=['GET'])
@jwt_required()
def get_lawyer_stats():
    """Get lawyer dashboard statistics."""
    user_id = int(get_jwt_identity())
    user = User.query.get(user_id)
    
    if not user or user.role != 'lawyer':
        return jsonify({'error': 'Unauthorized'}), 403
    
    lawyer = user.lawyer_profile
    if not lawyer:
        return jsonify({'error': 'Lawyer profile not found'}), 404
    
    # Get booking stats
    total_bookings = Booking.query.filter_by(lawyer_id=lawyer.id).count()
    pending_bookings = Booking.query.filter_by(lawyer_id=lawyer.id, status='pending').count()
    completed_bookings = Booking.query.filter_by(lawyer_id=lawyer.id, status='completed').count()
    
    return jsonify({
        'total_bookings': total_bookings,
        'pending_bookings': pending_bookings,
        'completed_bookings': completed_bookings,
        'rating': lawyer.rating,
        'total_reviews': lawyer.total_reviews,
        'is_verified': lawyer.is_verified,
        'profile_completion': calculate_profile_completion(lawyer)
    }), 200


def calculate_profile_completion(lawyer: LawyerProfile) -> int:
    """Calculate profile completion percentage."""
    fields = [
        lawyer.bar_council_id,
        lawyer.registration_number,
        lawyer.experience,
        lawyer.location,
        lawyer.bio,
        lawyer.consultation_fee,
        lawyer.office_address,
        lawyer.specializations,
        lawyer.education,
        lawyer.working_hours
    ]
    
    filled = sum(1 for f in fields if f)
    return int((filled / len(fields)) * 100)


@lawyer_bp.route('/bookings', methods=['GET'])
@jwt_required()
def get_lawyer_bookings():
    """Get lawyer's bookings."""
    user_id = int(get_jwt_identity())
    user = User.query.get(user_id)
    
    if not user or user.role != 'lawyer':
        return jsonify({'error': 'Unauthorized'}), 403
    
    lawyer = user.lawyer_profile
    if not lawyer:
        return jsonify({'error': 'Lawyer profile not found'}), 404
    
    status = request.args.get('status')
    
    query = Booking.query.filter_by(lawyer_id=lawyer.id)
    
    if status:
        query = query.filter_by(status=status)
    
    bookings = query.order_by(Booking.date.desc()).all()
    
    return jsonify({
        'bookings': [b.to_dict() for b in bookings]
    }), 200


@lawyer_bp.route('/bookings/<int:booking_id>', methods=['PUT'])
@jwt_required()
def update_booking_status(booking_id):
    """Update booking status."""
    user_id = int(get_jwt_identity())
    user = User.query.get(user_id)
    
    if not user or user.role != 'lawyer':
        return jsonify({'error': 'Unauthorized'}), 403
    
    lawyer = user.lawyer_profile
    booking = Booking.query.filter_by(id=booking_id, lawyer_id=lawyer.id).first()
    
    if not booking:
        return jsonify({'error': 'Booking not found'}), 404
    
    data = request.get_json()
    
    if 'status' in data:
        if data['status'] not in ['pending', 'confirmed', 'completed', 'cancelled']:
            return jsonify({'error': 'Invalid status'}), 400
        booking.status = data['status']
    
    if 'notes' in data:
        booking.notes = data['notes']
    
    db.session.commit()
    
    return jsonify(booking.to_dict()), 200


# Case Portfolio Routes
@lawyer_bp.route('/cases', methods=['GET'])
@jwt_required()
def get_lawyer_cases():
    """Get lawyer's case portfolio."""
    user_id = int(get_jwt_identity())
    user = User.query.get(user_id)
    
    if not user or user.role != 'lawyer':
        return jsonify({'error': 'Unauthorized'}), 403
    
    lawyer = user.lawyer_profile
    if not lawyer:
        return jsonify({'error': 'Lawyer profile not found'}), 404
    
    cases = CasePortfolio.query.filter_by(lawyer_id=lawyer.id).order_by(
        CasePortfolio.created_at.desc()
    ).all()
    
    return jsonify({
        'cases': [c.to_dict() for c in cases]
    }), 200


@lawyer_bp.route('/cases', methods=['POST'])
@jwt_required()
def add_case():
    """Add a new case to portfolio."""
    user_id = int(get_jwt_identity())
    user = User.query.get(user_id)
    
    if not user or user.role != 'lawyer':
        return jsonify({'error': 'Unauthorized'}), 403
    
    lawyer = user.lawyer_profile
    if not lawyer:
        return jsonify({'error': 'Lawyer profile not found'}), 404
    
    data = request.get_json()
    
    case = CasePortfolio(
        lawyer_id=lawyer.id,
        title=data.get('title'),
        case_type=data.get('case_type'),
        year=data.get('year'),
        outcome=data.get('outcome'),
        description=data.get('description'),
        court_name=data.get('court_name'),
        verification_status='pending'
    )
    
    db.session.add(case)
    db.session.commit()
    
    return jsonify(case.to_dict()), 201


@lawyer_bp.route('/cases/<int:case_id>', methods=['PUT'])
@jwt_required()
def update_case(case_id):
    """Update a case in portfolio."""
    user_id = int(get_jwt_identity())
    user = User.query.get(user_id)
    
    if not user or user.role != 'lawyer':
        return jsonify({'error': 'Unauthorized'}), 403
    
    lawyer = user.lawyer_profile
    case = CasePortfolio.query.filter_by(id=case_id, lawyer_id=lawyer.id).first()
    
    if not case:
        return jsonify({'error': 'Case not found'}), 404
    
    data = request.get_json()
    
    if 'title' in data:
        case.title = data['title']
    if 'case_type' in data:
        case.case_type = data['case_type']
    if 'year' in data:
        case.year = data['year']
    if 'outcome' in data:
        case.outcome = data['outcome']
    if 'description' in data:
        case.description = data['description']
    if 'court_name' in data:
        case.court_name = data['court_name']
    
    db.session.commit()
    
    return jsonify(case.to_dict()), 200


@lawyer_bp.route('/cases/<int:case_id>', methods=['DELETE'])
@jwt_required()
def delete_case(case_id):
    """Delete a case from portfolio."""
    user_id = int(get_jwt_identity())
    user = User.query.get(user_id)
    
    if not user or user.role != 'lawyer':
        return jsonify({'error': 'Unauthorized'}), 403
    
    lawyer = user.lawyer_profile
    case = CasePortfolio.query.filter_by(id=case_id, lawyer_id=lawyer.id).first()
    
    if not case:
        return jsonify({'error': 'Case not found'}), 404
    
    db.session.delete(case)
    db.session.commit()
    
    return jsonify({'message': 'Case deleted successfully'}), 200
