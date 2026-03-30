"""
LawConnect - Authentication Routes
"""
from flask import Blueprint, request, jsonify
from flask_jwt_extended import (
    create_access_token,
    jwt_required,
    get_jwt_identity
)
from models import db, User, LawyerProfile

auth_bp = Blueprint('auth', __name__, url_prefix='/auth')


@auth_bp.route('/register', methods=['POST'])
def register():
    """Register a new user."""
    data = request.get_json()
    
    if not data:
        return jsonify({'error': 'No data provided'}), 400
    
    required_fields = ['name', 'email', 'password']
    for field in required_fields:
        if field not in data:
            return jsonify({'error': f'Missing required field: {field}'}), 400
    
    # Check if user already exists
    if User.query.filter_by(email=data['email']).first():
        return jsonify({'error': 'Email already registered'}), 409
    
    # Create user
    user = User(
        name=data['name'],
        email=data['email'],
        role=data.get('role', 'user'),
        phone=data.get('phone'),
        status='active' if data.get('role') != 'lawyer' else 'pending'
    )
    user.set_password(data['password'])
    
    db.session.add(user)
    db.session.flush()  # Get user.id
    
    # If registering as lawyer, create lawyer profile
    if data.get('role') == 'lawyer':
        lawyer_profile = LawyerProfile(
            user_id=user.id,
            bar_council_id=data.get('barCouncilId'),
            registration_number=data.get('registrationNumber'),
            experience=data.get('experience'),
            location=data.get('location'),
            specializations=data.get('specializations', []),
            consultation_fee=data.get('consultationFee', 0),
            office_address=data.get('officeAddress'),
            bio=data.get('bio'),
            education=data.get('education', []),
            certifications=data.get('certifications', []),
            working_hours=data.get('workingHours', {}),
        )
        db.session.add(lawyer_profile)
    
    db.session.commit()
    
    # Generate token
    access_token = create_access_token(identity=str(user.id))
    
    return jsonify({
        'message': 'Registration successful',
        'access_token': access_token,
        'user': user.to_dict()
    }), 201


@auth_bp.route('/login', methods=['POST'])
def login():
    """Login user and return JWT token."""
    data = request.get_json()
    
    if not data or not data.get('email') or not data.get('password'):
        return jsonify({'error': 'Email and password required'}), 400
    
    user = User.query.filter_by(email=data['email']).first()
    
    if not user or not user.check_password(data['password']):
        return jsonify({'error': 'Invalid email or password'}), 401
    
    if user.status == 'suspended':
        return jsonify({'error': 'Account suspended. Contact support.'}), 403
    
    # Generate token
    access_token = create_access_token(identity=str(user.id))
    
    response_data = {
        'message': 'Login successful',
        'access_token': access_token,
        'user': user.to_dict()
    }
    
    # Include lawyer profile if applicable
    if user.role == 'lawyer' and user.lawyer_profile:
        response_data['lawyer_profile'] = user.lawyer_profile.to_dict()
    
    return jsonify(response_data), 200


@auth_bp.route('/profile', methods=['GET'])
@jwt_required()
def get_profile():
    """Get current user profile."""
    user_id = int(get_jwt_identity())
    user = User.query.get(user_id)
    
    if not user:
        return jsonify({'error': 'User not found'}), 404
    
    response = user.to_dict()
    
    if user.role == 'lawyer' and user.lawyer_profile:
        response['lawyer_profile'] = user.lawyer_profile.to_dict()
    
    return jsonify(response), 200


@auth_bp.route('/profile', methods=['PUT'])
@jwt_required()
def update_profile():
    """Update user profile."""
    user_id = int(get_jwt_identity())
    user = User.query.get(user_id)
    
    if not user:
        return jsonify({'error': 'User not found'}), 404
    
    data = request.get_json()
    print(data)
    # Update basic user fields
    if 'name' in data:
        user.name = data['name']
    if 'phone' in data:
        user.phone = data['phone']
    if 'profile_image' in data:
        user.profile_image = data['profile_image']
    
    # Update lawyer profile if applicable
    if user.role == 'lawyer' and user.lawyer_profile:
        profile = user.lawyer_profile
        print(profile)
        if 'barCouncilId' in data:
            profile.bar_council_id = data['bar_council_id']
        if 'registrationNumber' in data:
            profile.registration_number = data['registrationNumber']
        if 'experience' in data:
            profile.experience = data['experience']
        if 'location' in data:
            profile.location = data['location']
        if 'bio' in data:
            profile.bio = data['bio']
        if 'consultationFee' in data:
            profile.consultation_fee = data['consultationFee']
        if 'officeAddress' in data:
            profile.office_address = data['officeAddress']
        if 'specializations' in data:
            profile.specializations = data['specializations']
        if 'education' in data:
            profile.education = data['education']
        if 'certifications' in data:
            profile.certifications = data['certifications']
        if 'workingHours' in data:
            profile.working_hours = data['workingHours']
    
    db.session.commit()
    
    response = user.to_dict()
    if user.role == 'lawyer' and user.lawyer_profile:
        response['lawyer_profile'] = user.lawyer_profile.to_dict()
    
    return jsonify(response), 200
