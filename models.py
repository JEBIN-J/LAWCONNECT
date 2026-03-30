"""
LawConnect Database Models
"""
from datetime import datetime
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()


class User(db.Model):
    """User model for all user types (user, lawyer, admin)."""
    __tablename__ = 'users'
    
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(20), default='user')  # user, lawyer, admin
    status = db.Column(db.String(20), default='active')  # active, pending, suspended
    profile_image = db.Column(db.String(255))
    phone = db.Column(db.String(20))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    lawyer_profile = db.relationship('LawyerProfile', backref='user', uselist=False, cascade='all, delete-orphan')
    consultations = db.relationship('Consultation', backref='user', lazy='dynamic', cascade='all, delete-orphan')
    bookings = db.relationship('Booking', foreign_keys='Booking.user_id', backref='client', lazy='dynamic')
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'email': self.email,
            'role': self.role,
            'status': self.status,
            'profile_image': self.profile_image,
            'phone': self.phone,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }


class LawyerProfile(db.Model):
    """Extended profile for lawyers."""
    __tablename__ = 'lawyer_profiles'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), unique=True, nullable=False)
    bar_council_id = db.Column(db.String(50), unique=True)
    registration_number = db.Column(db.String(50))
    experience = db.Column(db.String(20))
    location = db.Column(db.String(100))
    bio = db.Column(db.Text)
    consultation_fee = db.Column(db.Numeric())
    office_address = db.Column(db.Text)
    specializations = db.Column(db.JSON)  # List of specializations
    education = db.Column(db.JSON)  # List of education entries
    certifications = db.Column(db.JSON)  # List of certifications
    working_hours = db.Column(db.JSON)  # Dict of day -> hours
    is_verified = db.Column(db.Boolean, default=False)
    verified_at = db.Column(db.DateTime)
    rating = db.Column(db.Float, default=0.0)
    total_reviews = db.Column(db.Integer, default=0)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    bookings = db.relationship('Booking', foreign_keys='Booking.lawyer_id', backref='lawyer_profile', lazy='dynamic')
    
    def to_dict(self):
        user = self.user
        return {
            'id': self.id,
            'user_id': self.user_id,
            'name': user.name if user else None,
            'email': user.email if user else None,
            'phone': user.phone if user else None,
            'profileImageUrl': user.profile_image if user else None,
            'barCouncilId': self.bar_council_id,
            'registrationNumber': self.registration_number,
            'experience': self.experience,
            'location': self.location,
            'bio': self.bio,
            'consultationFee': str(self.consultation_fee) if self.consultation_fee else '0',
            'officeAddress': self.office_address,
            'specializations': self.specializations or [],
            'education': self.education or [],
            'certifications': self.certifications or [],
            'workingHours': self.working_hours or {},
            'is_verified': self.is_verified,
            'rating': self.rating,
            'total_reviews': self.total_reviews,
        }


class Consultation(db.Model):
    """Chat/consultation history."""
    __tablename__ = 'consultations'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    # Note: 'query_text' instead of 'query' to avoid conflict with SQLAlchemy's .query attribute
    query_text = db.Column(db.Text, nullable=False)
    response = db.Column(db.Text)
    relevant_laws = db.Column(db.JSON)
    confidence = db.Column(db.Float)
    is_voice = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'query': self.query_text,  # Keep 'query' in API response for backwards compatibility
            'response': self.response,
            'relevant_laws': self.relevant_laws or [],
            'confidence': self.confidence,
            'is_voice': self.is_voice,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }


class Document(db.Model):
    """Uploaded documents for analysis."""
    __tablename__ = 'documents'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    filename = db.Column(db.String(255), nullable=False)
    file_path = db.Column(db.String(255), nullable=False)
    file_type = db.Column(db.String(50))
    analysis_result = db.Column(db.JSON)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationship
    user = db.relationship('User', backref=db.backref('documents', lazy='dynamic'))
    
    def to_dict(self):
        return {
            'id': self.id,
            'filename': self.filename,
            'file_type': self.file_type,
            'analysis_result': self.analysis_result,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }


class KnowledgeBase(db.Model):
    """Knowledge base articles."""
    __tablename__ = 'knowledge_base'
    
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(255), nullable=False)
    content = db.Column(db.Text, nullable=False)
    category = db.Column(db.String(100))
    tags = db.Column(db.JSON)
    act_name = db.Column(db.String(255))
    section = db.Column(db.String(50))
    created_by = db.Column(db.Integer, db.ForeignKey('users.id'))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'title': self.title,
            'content': self.content,
            'category': self.category,
            'tags': self.tags or [],
            'act_name': self.act_name,
            'section': self.section,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }


class Booking(db.Model):
    """Consultation bookings between users and lawyers."""
    __tablename__ = 'bookings'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    lawyer_id = db.Column(db.Integer, db.ForeignKey('lawyer_profiles.id'), nullable=False)
    date = db.Column(db.Date, nullable=False)
    time_slot = db.Column(db.String(50), nullable=False)
    status = db.Column(db.String(20), default='pending')  # pending, confirmed, completed, cancelled
    notes = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'lawyer_id': self.lawyer_id,
            'client_name': self.client.name if self.client else None,
            'date': self.date.isoformat() if self.date else None,
            'time_slot': self.time_slot,
            'status': self.status,
            'notes': self.notes,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }


class CasePortfolio(db.Model):
    """Lawyer case portfolio for showcasing experience."""
    __tablename__ = 'case_portfolios'
    
    id = db.Column(db.Integer, primary_key=True)
    lawyer_id = db.Column(db.Integer, db.ForeignKey('lawyer_profiles.id'), nullable=False)
    title = db.Column(db.String(200), nullable=False)
    case_type = db.Column(db.String(100))
    year = db.Column(db.String(10))
    outcome = db.Column(db.String(50))  # Won, Settled, Lost, Ongoing, Dismissed
    description = db.Column(db.Text)
    court_name = db.Column(db.String(200))
    verification_status = db.Column(db.String(20), default='pending')  # pending, verified
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationship
    lawyer = db.relationship('LawyerProfile', backref='cases')
    
    def to_dict(self):
        return {
            'id': self.id,
            'lawyer_id': self.lawyer_id,
            'title': self.title,
            'case_type': self.case_type,
            'year': self.year,
            'outcome': self.outcome,
            'description': self.description,
            'court_name': self.court_name,
            'verification_status': self.verification_status,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }
