# Student Score Predictor - Project Structure

## 📁 Project Files Overview

### Core Application Files
- **`app.py`** - Main Flask application with integrated web interface and API
- **`train_model.py`** - ML model training script and StudentScorePredictor class
- **`generate_data.py`** - Synthetic dataset generation script
- **`requirements.txt`** - Python dependencies (updated for compatibility)

### Documentation
- **`README.md`** - Project documentation and setup instructions
- **`DEPLOYMENT.md`** - Deployment guidelines and instructions
- **`PROJECT_STRUCTURE.md`** - This file - explains project organization

### Data & Models
- **`data/student_scores.csv`** - Generated training dataset (1000 samples)
- **`models/linear_regression_model.pkl`** - Trained ML model
- **`models/scaler.pkl`** - Feature scaler for preprocessing
- **`models/feature_names.txt`** - Feature names for model
- **`models/prediction_results.png`** - Model performance visualization

### Development Files
- **`DL_Project.code-workspace`** - VS Code workspace configuration (optional)

## 🚀 How to Run

1. **Install dependencies**: `pip install -r requirements.txt`
2. **Run the application**: `python app.py`
3. **Access the web interface**: `http://localhost:5000`

## 🧹 Removed Files (Cleanup)

The following unnecessary files were removed to clean up the project:

- `backend/` - Duplicate backend files (all moved to root)
- `frontend/` - Separate React frontend (replaced with integrated Flask app)
- `static/` - Empty static folder (not needed)
- `__pycache__/` - Python cache files
- `run.py` - Outdated setup script with old package versions
- `start.bat` - Windows batch file (redundant)

## 📊 Current Project Status

✅ **Fully Functional**: The application is a unified Flask app with:
- Interactive web interface
- RESTful API endpoints
- Trained ML model (R² = 0.72)
- Real-time predictions
- Feature importance analysis
- Input validation and error handling

The project is now clean, organized, and ready for development or deployment!