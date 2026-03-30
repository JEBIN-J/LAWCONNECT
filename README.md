# LawConnect - AI-Powered Indian Legal Assistant

Flask-based backend API with RAG (Retrieval-Augmented Generation) using Gemma 2B and LoRA fine-tuning.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set Environment Variables
```bash
# Create .env file
SECRET_KEY=your-secret-key
JWT_SECRET_KEY=your-jwt-secret
DATABASE_URL=mysql+pymysql://root:password@localhost/lawconnect
```

### 3. Initialize Database
```bash
python -c "from app import app, init_db; init_db(app)"
```

### 4. Run Data Pipeline (First Time)
```bash
python scripts/pdf_extractor.py
python scripts/section_parser.py
python scripts/chunker.py
python scripts/embedding_generator.py
```

### 5. Start Server
```bash
python app.py
# or
flask run --host=0.0.0.0 --port=5000
```

## API Endpoints

### Authentication
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/auth/register` | Register new user |
| POST | `/auth/login` | Login and get JWT token |
| GET | `/auth/profile` | Get current user profile |
| PUT | `/auth/profile` | Update profile |

### Consultation (AI Chat)
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/consultation` | Send legal query (RAG-powered) |
| GET | `/consultation` | Get chat history |

### Document Analysis
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/document/analyze` | Upload and analyze document |
| GET | `/document` | Get user's documents |
| GET | `/document/<id>` | Get specific document |

### Lawyers
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/lawyers/recommend` | Search/recommend lawyers |
| GET | `/lawyers/<id>` | Get lawyer profile |
| PUT | `/lawyers/<id>` | Update lawyer profile |
| POST | `/lawyers/<id>/upload-image` | Upload profile image |

### Lawyer Dashboard
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/lawyer/stats` | Get lawyer statistics |
| GET | `/lawyer/bookings` | Get lawyer's bookings |
| PUT | `/lawyer/bookings/<id>` | Update booking status |

### User Dashboard
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/user/stats` | Get user statistics |
| GET | `/user/bookings` | Get user's bookings |
| POST | `/user/bookings` | Create booking |
| DELETE | `/user/bookings/<id>` | Cancel booking |

### Knowledge Base
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/knowledge-base` | Search knowledge base |
| GET | `/knowledge-base/<id>` | Get article |
| POST | `/knowledge-base` | Create article (admin) |
| PUT | `/knowledge-base/<id>` | Update article (admin) |
| DELETE | `/knowledge-base/<id>` | Delete article (admin) |

### Admin
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/admin/stats` | Dashboard statistics |
| GET | `/admin/pending-lawyers` | Pending verifications |
| POST | `/admin/verify-lawyer/<id>` | Verify lawyer |
| DELETE | `/admin/reject-lawyer/<id>` | Reject lawyer |
| GET | `/admin/users` | Get all users |
| PUT | `/admin/users/<id>` | Update user status |
| DELETE | `/admin/users/<id>` | Delete user |

### System
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |

## Project Structure

```
backend/
├── app.py              # Flask application factory
├── config.py           # Configuration settings
├── models.py           # SQLAlchemy models
├── routes/             # API blueprints
│   ├── auth.py
│   ├── consultation.py
│   ├── document.py
│   ├── lawyers.py
│   ├── admin.py
│   ├── knowledge_base.py
│   └── user.py
├── model_server/       # AI components
│   ├── rag_pipeline.py
│   ├── inference.py
│   └── prompts.py
├── scripts/            # Data processing
│   ├── pdf_extractor.py
│   ├── section_parser.py
│   ├── chunker.py
│   ├── embedding_generator.py
│   └── dataset_generator.py
├── training/           # LoRA training
│   └── lawconnect_lora_training.ipynb
├── embeddings/         # FAISS index
└── docs/               # Legal PDFs
```

## Default Admin Account
- Email: `admin@lawconnect.com`
- Password: `admin123`

> ⚠️ **Change the admin password in production!**

## License

MIT License
