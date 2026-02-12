# Student Score Predictor

A unified machine learning application that predicts student scores using Linear Regression. This integrated application combines ML model training, API, and web interface in a single Flask server.

## 🎯 Features

- **Integrated Application**: Single Flask server with embedded web interface
- **Linear Regression Model**: Predicts student scores based on multiple factors
- **Interactive Web Interface**: Beautiful, responsive web UI with real-time predictions
- **Automatic Setup**: One-click setup and launch with dependency management
- **Feature Engineering**: Advanced feature creation for better predictions
- **Model Insights**: Feature importance visualization and performance tips
- **Cross-Platform**: Works on Windows, Linux, and macOS

## 📊 Prediction Factors

The model considers the following factors:
- **Study Hours**: Daily study time
- **Attendance Rate**: Class attendance percentage
- **Previous Scores**: Historical academic performance
- **Sleep Hours**: Daily sleep duration
- **Extracurricular Hours**: Time spent on extracurricular activities

## 🏗️ Integrated Architecture

```
DL_Project/
├── app.py                   # Unified Flask application (API + Web UI)
├── train_model.py          # ML model training and evaluation
├── generate_data.py        # Synthetic dataset generation
├── run.py                  # Automated setup and launch script
├── start.bat              # Windows quick-start batch file
├── requirements.txt       # Python dependencies
├── data/                  # Generated datasets
├── models/               # Trained model files
└── static/              # Web assets (auto-created)
```

## 🚀 Quick Start (Recommended)

### Super Easy Method - Windows
1. **Double-click `start.bat`** - That's it! The script will:
   - Check Python installation
   - Install all dependencies
   - Generate data and train model
   - Launch the application

### Universal Method - Any OS
1. **Ensure Python 3.8+ is installed**
2. **Run the setup script**:
   ```bash
   python run.py
   ```

The application will be available at **http://localhost:5000**

## 🚀 Manual Setup (Alternative)

### Prerequisites
- Python 3.8+ (with pip)

### Steps
1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate data and train model**:
   ```bash
   python generate_data.py
   python train_model.py
   ```

3. **Run the application**:
   ```bash
   python app.py
   ```

The integrated application will be available at **http://localhost:5000**

## 🎮 Usage

1. **Launch the application** using one of the quick start methods above

2. **Open your browser** and navigate to `http://localhost:5000`

3. **Fill in the student information**:
   - Study hours per day (0-24)
   - Attendance rate (0-100%)
   - Previous scores (0-100%)
   - Sleep hours per day (0-24)
   - Extracurricular hours per day (0-24)

4. **Click "Predict Score"** to get the prediction

5. **View results** including:
   - Predicted score and grade
   - Feature importance analysis
   - Performance recommendations

## 🔧 API Endpoints (for developers)

### Base URL: `http://localhost:5000`

#### 1. Web Interface
```
GET /
```
Serves the integrated web application.

#### 2. Health Check
```
GET /api/health
```
Returns API status and model information.

#### 3. Predict Score
```
POST /api/predict
Content-Type: application/json

{
  "study_hours": 6.5,
  "attendance_rate": 85.0,
  "previous_scores": 78.0,
  "sleep_hours": 7.5,
  "extracurricular_hours": 2.0
}
```

#### 4. Model Information
```
GET /api/model-info
```
Returns model details and feature importance.

## 🧠 Model Details

### Algorithm: Linear Regression
- **Type**: Supervised Learning
- **Task**: Regression
- **Features**: 8 (5 input + 3 engineered)
- **Target**: Student final score (0-100)

### Feature Engineering
1. **Study Efficiency**: `study_hours × (attendance_rate / 100)`
2. **Sleep Quality**: `8 - |sleep_hours - 7.5|`
3. **Work-Life Balance**: `study_hours / (extracurricular_hours + 1)`

### Model Performance
- **R² Score**: ~0.85-0.90
- **RMSE**: ~5-8 points
- **MAE**: ~4-6 points

## 📈 Dataset

The application uses a synthetic dataset with 1000 student records, featuring:
- Realistic distributions for all variables
- Logical relationships between features and target
- Sufficient variance for robust model training

## 🛠️ Technology Stack

### Backend
- **Framework**: Flask (Python web framework)
- **ML Library**: scikit-learn (Linear Regression)
- **Data Processing**: pandas, numpy
- **Model Persistence**: joblib

### Frontend
- **Embedded HTML/CSS/JavaScript**: Responsive web interface
- **Styling**: Bootstrap 5 + Custom CSS with gradients
- **API Communication**: Native Fetch API
- **Charts**: Progress bars for feature importance

### Integration
- **Single Server**: Flask serves both API and web interface
- **No Build Step**: Direct HTML template rendering
- **Auto Setup**: Python script handles all dependencies
- **Cross-Platform**: Works on Windows, Linux, macOS

## 🐛 Troubleshooting

### Common Issues

1. **Python not found**:
   - Install Python 3.8+ from [python.org](https://python.org)
   - Ensure Python is added to system PATH

2. **Permission errors**:
   - Run as administrator (Windows) or use `sudo` (Linux/Mac)
   - Or use virtual environment: `python -m venv venv`

3. **Module import errors**:
   - Run `pip install -r requirements.txt`
   - Try `python -m pip install --upgrade pip`

4. **Port already in use**:
   - Change port in `app.py`: `app.run(port=5001)`
   - Or stop other applications using port 5000

5. **Model training fails**:
   - Check if `data/` and `models/` directories exist
   - Ensure sufficient disk space
   - Check Python console for specific error messages

### Quick Fixes

- **Fresh install**: Delete `data/` and `models/` folders, run setup again
- **Reset everything**: Delete all generated files, run `python run.py`
- **Check logs**: Run `python app.py` directly to see detailed error messages

## 📚 Future Enhancements

- [ ] Add more ML algorithms (Random Forest, XGBoost) with comparison
- [ ] Implement confidence intervals for predictions
- [ ] Add data visualization charts (scatter plots, histograms)
- [ ] Include model performance metrics display
- [ ] Add data upload functionality for custom datasets
- [ ] Implement batch prediction capability
- [ ] Add user authentication and session management
- [ ] Create REST API documentation with Swagger
- [ ] Add model versioning and A/B testing
- [ ] Implement real-time model retraining

## 🎓 Educational Value

This project demonstrates:
- **Machine Learning Pipeline**: From data generation to model deployment
- **Full-Stack Integration**: ML backend with web frontend
- **Feature Engineering**: Creating meaningful features from raw data
- **Model Interpretation**: Understanding feature importance
- **Production Deployment**: Single-file application ready for hosting
- **User Experience**: Making ML accessible through intuitive interfaces

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes and test thoroughly
4. Commit your changes (`git commit -m 'Add amazing feature'`)
5. Push to the branch (`git push origin feature/amazing-feature`)
6. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👥 Authors

- **Your Name** - Initial work and integration

## 🙏 Acknowledgments

- **scikit-learn** for comprehensive machine learning algorithms
- **Flask** for the lightweight and powerful web framework
- **Bootstrap** for responsive and beautiful UI components
- **pandas & numpy** for efficient data manipulation
- **The Python Community** for excellent documentation and support
