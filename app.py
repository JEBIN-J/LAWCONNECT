"""
LawConnect - Flask Application Factory

Main entry point for the LawConnect API server.
"""
import os
from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS
from flask_jwt_extended import JWTManager
from flask_migrate import Migrate

from config import config
from models import db


# Extensions
jwt = JWTManager()
migrate = Migrate()


def create_app(config_name=None):
    """Application factory."""
    if config_name is None:
        config_name = os.getenv('FLASK_ENV', 'development')
    
    app = Flask(__name__)
    app.config.from_object(config[config_name])
    
    # Initialize extensions
    db.init_app(app)
    jwt.init_app(app)
    migrate.init_app(app, db)
    CORS(app)
    
    # Create upload folder
    os.makedirs(app.config.get('UPLOAD_FOLDER', 'uploads'), exist_ok=True)
    
    # Register blueprints
    from routes.auth import auth_bp
    from routes.consultation import consultation_bp, init_ai_components
    from routes.document import document_bp
    from routes.lawyers import lawyers_bp, lawyer_bp
    from routes.admin import admin_bp
    from routes.knowledge_base import knowledge_bp
    from routes.user import user_bp
    
    app.register_blueprint(auth_bp)
    app.register_blueprint(consultation_bp)
    app.register_blueprint(document_bp)
    app.register_blueprint(lawyers_bp)
    app.register_blueprint(lawyer_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(knowledge_bp)
    app.register_blueprint(user_bp)
    
    # Initialize AI components
    with app.app_context():
        try:
            init_ai_components(app)
        except Exception as e:
            print(f"Warning: AI components not initialized: {e}")
    
    # Health check endpoint
    @app.route('/health', methods=['GET'])
    def health_check():
        """Health check endpoint."""
        from routes.consultation import rag_pipeline, inference_engine
        
        rag_loaded = rag_pipeline is not None and rag_pipeline._loaded if rag_pipeline else False
        model_loaded = inference_engine.is_loaded() if inference_engine else False
        
        return jsonify({
            'status': 'healthy',
            'model_loaded': model_loaded,
            'rag_loaded': rag_loaded,
            'version': '1.0.0'
        })
    
    # Serve uploaded files
    @app.route('/uploads/<path:filename>')
    def serve_upload(filename):
        return send_from_directory(app.config.get('UPLOAD_FOLDER', 'uploads'), filename)
    
    # Error handlers
    @app.errorhandler(400)
    def bad_request(error):
        return jsonify({'error': 'Bad request', 'message': str(error)}), 400
    
    @app.errorhandler(401)
    def unauthorized(error):
        return jsonify({'error': 'Unauthorized', 'message': 'Authentication required'}), 401
    
    @app.errorhandler(403)
    def forbidden(error):
        return jsonify({'error': 'Forbidden', 'message': 'Access denied'}), 403
    
    @app.errorhandler(404)
    def not_found(error):
        return jsonify({'error': 'Not found', 'message': 'Resource not found'}), 404
    
    @app.errorhandler(500)
    def internal_error(error):
        return jsonify({'error': 'Internal server error', 'message': str(error)}), 500
    
    # JWT error handlers
    @jwt.expired_token_loader
    def expired_token_callback(jwt_header, jwt_payload):
        return jsonify({
            'error': 'Token expired',
            'message': 'Please login again'
        }), 401
    
    @jwt.invalid_token_loader
    def invalid_token_callback(error):
        print(f"DEBUG: Invalid token error: {error}")
        return jsonify({
            'error': 'Invalid token',
            'message': 'Token is invalid or malformed'
        }), 401
    
    @jwt.unauthorized_loader
    def unauthorized_callback(error):
        print(f"DEBUG: Unauthorized error: {error}")
        return jsonify({
            'error': 'Missing token',
            'message': 'Authorization header is required'
        }), 401
    
    return app


def init_db(app):
    """Initialize database with tables and seed data."""
    with app.app_context():
        db.create_all()
        
        # Create admin user if not exists
        from models import User
        admin = User.query.filter_by(email='admin@lawconnect.com').first()
        if not admin:
            admin = User(
                name='Admin',
                email='admin@lawconnect.com',
                role='admin',
                status='active'
            )
            admin.set_password('admin123')  # Change in production!
            db.session.add(admin)
            db.session.commit()
            print("Admin user created: admin@lawconnect.com / admin123")


# Create app instance
app = create_app()


if __name__ == '__main__':
    # Initialize database
    init_db(app)
    
    # Run server
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        use_reloader=False,  # <--- MUST BE FALSE
        threaded=False
    )
