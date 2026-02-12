from flask import Flask, request, jsonify, send_from_directory, render_template_string
import pandas as pd
import numpy as np
import joblib
import os
import sys
import subprocess
import json

# Import our model class
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from train_model import FutureAcademicPredictor

app = Flask(__name__, static_folder='static', static_url_path='/static')

# Global model instance
predictor = None

def initialize_model():
    """Initialize and load the trained model"""
    global predictor
    predictor = FutureAcademicPredictor()
    
    # Check if model exists, if not train it
    model_path = 'models/linear_regression_model.pkl'
    if os.path.exists(model_path):
        predictor.load_model()
        print("🎯 Future Academic Performance Model loaded successfully!")
    else:
        print("Model not found. Training new model...")
        train_new_model()

def train_new_model():
    """Train a new model if one doesn't exist"""
    global predictor
    
    # Check if data exists, if not generate it
    data_path = 'data/student_academic_prediction.csv'
    if not os.path.exists(data_path):
        print("Generating academic prediction data...")
        exec(open('generate_data.py').read())
    
    # Load data and train model
    data = predictor.load_data(data_path)
    X, y = predictor.prepare_features(data)
    predictor.train(X, y)
    predictor.save_model()
    print("New future academic performance model trained and saved!")

# Frontend HTML Template
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Student Score Predictor</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body {
            margin: 0;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', 'Oxygen', 'Ubuntu', 'Cantarell', 'Fira Sans', 'Droid Sans', 'Helvetica Neue', sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }
        .card-custom {
            backdrop-filter: blur(10px);
            background: rgba(255, 255, 255, 0.9);
            border: none;
            box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
            border-radius: 15px;
        }
        .btn-gradient {
            background: linear-gradient(45deg, #667eea, #764ba2);
            border: none;
            color: white;
            transition: all 0.3s ease;
        }
        .btn-gradient:hover {
            background: linear-gradient(45deg, #764ba2, #667eea);
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
            color: white;
        }
        .result-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-radius: 15px;
            animation: slideIn 0.5s ease-out;
        }
        @keyframes slideIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .loading-spinner {
            border: 3px solid rgba(255, 255, 255, 0.3);
            border-top: 3px solid white;
            border-radius: 50%;
            width: 30px;
            height: 30px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        .hidden { display: none !important; }
    </style>
</head>
<body>
    <div class="container-fluid py-5">
        <div class="row justify-content-center">
            <div class="col-lg-10">
                <!-- Header -->
                <div class="card card-custom mb-4">
                    <div class="card-body text-center">
                        <h1 class="mb-3" style="color: #667eea; font-weight: bold;">🎓 Future Academic Performance Predictor</h1>
                        <p class="lead text-muted">Predict a student's <strong>next semester GPA</strong> using current academic habits, lifestyle factors, and support systems</p>
                        <div class="alert alert-info" style="background: linear-gradient(135deg, #667eea20, #764ba220); border: none;">
                            <strong>🎯 What this predicts:</strong> Next semester GPA based on current patterns and behaviors
                        </div>
                    </div>
                </div>

                <div class="row">
                    <!-- Input Form -->
                    <div class="col-lg-6">
                        <div class="card card-custom mb-4">
                            <div class="card-header bg-transparent">
                                <h4 class="mb-0" style="color: #667eea;">📊 Current Student Profile</h4>
                                <small class="text-muted">Enter current academic habits and circumstances</small>
                            </div>
                            <div class="card-body">
                                <form id="predictionForm">
                                    <div class="row">
                                        <div class="col-md-6">
                                            <div class="mb-3">
                                                <label class="form-label">📚 Study Hours per Day</label>
                                                <div class="input-group">
                                                    <input type="number" class="form-control" id="study_hours" step="0.1" min="0" max="24" placeholder="e.g., 6.5" required>
                                                    <span class="input-group-text">hours</span>
                                                </div>
                                                <div class="form-text">Average hours spent studying daily</div>
                                            </div>
                                        </div>
                                        <div class="col-md-6">
                                            <div class="mb-3">
                                                <label class="form-label">📅 Attendance Rate</label>
                                                <div class="input-group">
                                                    <input type="number" class="form-control" id="attendance_rate" step="0.1" min="0" max="100" placeholder="e.g., 90" required>
                                                    <span class="input-group-text">%</span>
                                                </div>
                                                <div class="form-text">Current semester attendance</div>
                                            </div>
                                        </div>
                                    </div>

                                    <div class="row">
                                        <div class="col-md-6">
                                            <div class="mb-3">
                                                <label class="form-label">🎯 Current GPA</label>
                                                <div class="input-group">
                                                    <input type="number" class="form-control" id="current_gpa" step="0.01" min="1.0" max="4.0" placeholder="e.g., 3.25" required>
                                                    <span class="input-group-text">/ 4.0</span>
                                                </div>
                                                <div class="form-text">Current cumulative GPA</div>
                                            </div>
                                        </div>
                                        <div class="col-md-6">
                                            <div class="mb-3">
                                                <label class="form-label">� Sleep Hours per Day</label>
                                                <div class="input-group">
                                                    <input type="number" class="form-control" id="sleep_hours" step="0.1" min="0" max="24" placeholder="e.g., 7.5" required>
                                                    <span class="input-group-text">hours</span>
                                                </div>
                                                <div class="form-text">Average nightly sleep</div>
                                            </div>
                                        </div>
                                    </div>

                                    <div class="row">
                                        <div class="col-md-6">
                                            <div class="mb-3">
                                                <label class="form-label">🏃 Extracurricular Hours</label>
                                                <div class="input-group">
                                                    <input type="number" class="form-control" id="extracurricular_hours" step="0.1" min="0" max="24" placeholder="e.g., 3" required>
                                                    <span class="input-group-text">hrs/day</span>
                                                </div>
                                                <div class="form-text">Sports, clubs, activities</div>
                                            </div>
                                        </div>
                                        <div class="col-md-6">
                                            <div class="mb-3">
                                                <label class="form-label">😰 Stress Level</label>
                                                <div class="input-group">
                                                    <input type="number" class="form-control" id="stress_level" step="0.1" min="1" max="10" placeholder="e.g., 4" required>
                                                    <span class="input-group-text">/ 10</span>
                                                </div>
                                                <div class="form-text">1 = very low, 10 = very high</div>
                                            </div>
                                        </div>
                                    </div>

                                    <div class="row">
                                        <div class="col-md-6">
                                            <div class="mb-3">
                                                <label class="form-label">👨‍👩‍👧‍👦 Family Support</label>
                                                <div class="input-group">
                                                    <input type="number" class="form-control" id="family_support" step="0.1" min="1" max="10" placeholder="e.g., 8" required>
                                                    <span class="input-group-text">/ 10</span>
                                                </div>
                                                <div class="form-text">1 = very low, 10 = very high</div>
                                            </div>
                                        </div>
                                        <div class="col-md-6">
                                            <div class="mb-3">
                                                <label class="form-label">💼 Part-time Job Hours</label>
                                                <div class="input-group">
                                                    <input type="number" class="form-control" id="part_time_job_hours" step="0.1" min="0" max="40" placeholder="e.g., 10" required>
                                                    <span class="input-group-text">hrs/week</span>
                                                </div>
                                                <div class="form-text">Weekly work hours (0 if none)</div>
                                            </div>
                                        </div>
                                    </div>

                                    <div class="d-grid gap-2">
                                        <button type="submit" class="btn btn-gradient btn-lg">🔮 Predict Next Semester GPA</button>
                                        <button type="button" class="btn btn-outline-secondary" onclick="loadSampleData()">📝 Load Sample Profile</button>
                                    </div>
                                </form>

                                <div id="errorAlert" class="alert alert-danger mt-3 hidden"></div>
                            </div>
                        </div>

                        <!-- Model Info -->
                        <div class="card card-custom">
                            <div class="card-header bg-transparent">
                                <h5 class="mb-0" style="color: #667eea;">🤖 Model Information</h5>
                            </div>
                            <div class="card-body">
                                <div class="row">
                                    <div class="col-md-6">
                                        <div class="mb-3">
                                            <strong>Model Type:</strong><br>
                                            <span class="badge bg-primary mt-1">Linear Regression</span>
                                        </div>
                                    </div>
                                    <div class="col-md-6">
                                        <div class="mb-3">
                                            <strong>Features:</strong><br>
                                            <span class="badge bg-success me-1 mt-1">study hours</span>
                                            <span class="badge bg-success me-1 mt-1">attendance</span>
                                            <span class="badge bg-success me-1 mt-1">previous scores</span>
                                            <span class="badge bg-success me-1 mt-1">sleep hours</span>
                                            <span class="badge bg-success me-1 mt-1">extracurricular</span>
                                        </div>
                                    </div>
                                </div>
                                <div class="mt-3 p-3" style="background-color: #f8f9fa; border-radius: 8px; font-size: 0.85rem;">
                                    <strong>ℹ️ About the Model:</strong><br>
                                    This Linear Regression model analyzes relationships between student behaviors and academic performance.
                                </div>
                            </div>
                        </div>
                    </div>

                    <!-- Results -->
                    <div class="col-lg-6">
                        <div id="loadingCard" class="card card-custom mb-4 hidden">
                            <div class="card-body text-center">
                                <div class="loading-spinner"></div>
                                <p class="mt-3 text-muted">Calculating prediction...</p>
                            </div>
                        </div>

                        <div id="resultsCard" class="card result-card hidden">
                            <div class="card-body">
                                <div class="text-center mb-4">
                                    <h3 class="mb-3">🎯 Next Semester GPA Prediction</h3>
                                    <div id="predictedScore" style="font-size: 4rem; font-weight: bold;"></div>
                                    <div id="predictedGrade" style="font-size: 1.5rem; margin-top: 10px;"></div>
                                    <p id="performanceMessage" class="mt-2" style="font-size: 1.1rem;"></p>
                                </div>

                                <hr class="my-4" style="border-color: rgba(255,255,255,0.3)">

                                <h5 class="mb-3">📊 Current Profile Summary</h5>
                                <div id="inputSummary" class="row mb-3"></div>

                                <hr class="my-4" style="border-color: rgba(255,255,255,0.3)">

                                <h5 class="mb-3">🔍 Prediction Factors</h5>
                                <p style="font-size: 0.9rem; opacity: 0.8;">Which current factors most influence your future GPA:</p>
                                <div id="featureImportance"></div>

                                <div class="mt-4 p-3" style="background-color: rgba(255,255,255,0.1); border-radius: 10px; font-size: 0.85rem;">
                                    <strong>💡 Future Success Tip:</strong> Your predicted GPA is based on current patterns. 
                                    Focus on the highest-impact factors above to improve your academic trajectory!
                                </div>
                            </div>
                        </div>

                        <div id="placeholderCard" class="card card-custom">
                            <div class="card-body text-center">
                                <div style="opacity: 0.6; font-size: 4rem;">🎓</div>
                                <h5 class="text-muted">Future GPA Prediction</h5>
                                <p class="text-muted">Fill out your current academic profile to predict next semester's GPA</p>
                                <div class="mt-3 p-3" style="background-color: #f8f9fa; border-radius: 8px; font-size: 0.85rem;">
                                    <strong>🔮 What you'll get:</strong><br>
                                    • Predicted next semester GPA<br>
                                    • Personalized recommendations<br>
                                    • Factor importance analysis
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    <script>
        function loadSampleData() {
            document.getElementById('study_hours').value = '6.5';
            document.getElementById('attendance_rate').value = '90';
            document.getElementById('current_gpa').value = '3.20';
            document.getElementById('sleep_hours').value = '7.5';
            document.getElementById('extracurricular_hours').value = '3';
            document.getElementById('stress_level').value = '4';
            document.getElementById('family_support').value = '8';
            document.getElementById('part_time_job_hours').value = '10';
        }

        function getGPAGrade(gpa) {
            if (gpa >= 3.8) return 'A';
            if (gpa >= 3.3) return 'B+';
            if (gpa >= 3.0) return 'B';
            if (gpa >= 2.7) return 'B-';
            if (gpa >= 2.3) return 'C+';
            if (gpa >= 2.0) return 'C';
            return 'Below C';
        }

        function getPerformanceMessage(gpa) {
            if (gpa >= 3.8) return 'Outstanding future performance predicted! 🌟';
            if (gpa >= 3.5) return 'Excellent academic trajectory! 👏';
            if (gpa >= 3.0) return 'Solid performance expected. Keep it up! 📈';
            if (gpa >= 2.5) return 'Room for improvement. Consider study adjustments. 📚';
            if (gpa >= 2.0) return 'Academic support recommended. 💪';
            return 'Significant intervention may be needed. �';
        }

        function showError(message) {
            const errorAlert = document.getElementById('errorAlert');
            errorAlert.textContent = message;
            errorAlert.classList.remove('hidden');
        }

        function hideError() {
            document.getElementById('errorAlert').classList.add('hidden');
        }

        function showLoading() {
            document.getElementById('loadingCard').classList.remove('hidden');
            document.getElementById('resultsCard').classList.add('hidden');
            document.getElementById('placeholderCard').classList.add('hidden');
        }

        function showResults(data) {
            document.getElementById('loadingCard').classList.add('hidden');
            document.getElementById('placeholderCard').classList.add('hidden');
            
            const gpa = data.predicted_gpa;
            document.getElementById('predictedScore').textContent = gpa.toFixed(2);
            document.getElementById('predictedGrade').textContent = 'Letter Grade: ' + getGPAGrade(gpa);
            document.getElementById('performanceMessage').textContent = getPerformanceMessage(gpa);

            // Input summary
            const inputSummary = document.getElementById('inputSummary');
            inputSummary.innerHTML = `
                <div class="col-md-6">
                    <div class="mb-2"><strong>📚 Study Hours:</strong> ${data.input_data.study_hours} hrs/day</div>
                    <div class="mb-2"><strong>📅 Attendance:</strong> ${data.input_data.attendance_rate}%</div>
                    <div class="mb-2"><strong>🎯 Current GPA:</strong> ${data.input_data.current_gpa}</div>
                    <div class="mb-2"><strong>😴 Sleep:</strong> ${data.input_data.sleep_hours} hrs/day</div>
                </div>
                <div class="col-md-6">
                    <div class="mb-2"><strong>🏃 Extracurricular:</strong> ${data.input_data.extracurricular_hours} hrs/day</div>
                    <div class="mb-2"><strong>😰 Stress Level:</strong> ${data.input_data.stress_level}/10</div>
                    <div class="mb-2"><strong>👨‍👩‍👧‍👦 Family Support:</strong> ${data.input_data.family_support}/10</div>
                    <div class="mb-2"><strong>💼 Part-time Work:</strong> ${data.input_data.part_time_job_hours} hrs/week</div>
                </div>
            `;

            // Feature importance
            const featureImportance = document.getElementById('featureImportance');
            const maxImportance = Math.max(...Object.values(data.feature_importance));
            let importanceHtml = '';
            
            Object.entries(data.feature_importance).forEach(([feature, importance]) => {
                const percentage = (importance / maxImportance) * 100;
                const displayName = feature.replace(/_/g, ' ').replace(/\\b\\w/g, l => l.toUpperCase());
                
                importanceHtml += `
                    <div class="mb-3">
                        <div class="d-flex justify-content-between mb-1">
                            <span style="font-size: 0.9rem;">${displayName}</span>
                            <span style="font-size: 0.8rem; opacity: 0.8;">${importance.toFixed(3)}</span>
                        </div>
                        <div class="progress" style="height: 8px; background-color: rgba(255,255,255,0.3);">
                            <div class="progress-bar" style="width: ${percentage}%; background-color: white;"></div>
                        </div>
                    </div>
                `;
            });
            
            featureImportance.innerHTML = importanceHtml;
            document.getElementById('resultsCard').classList.remove('hidden');
        }

        document.getElementById('predictionForm').addEventListener('submit', async function(e) {
            e.preventDefault();
            hideError();
            
            const formData = {
                study_hours: parseFloat(document.getElementById('study_hours').value),
                attendance_rate: parseFloat(document.getElementById('attendance_rate').value),
                current_gpa: parseFloat(document.getElementById('current_gpa').value),
                sleep_hours: parseFloat(document.getElementById('sleep_hours').value),
                extracurricular_hours: parseFloat(document.getElementById('extracurricular_hours').value),
                stress_level: parseFloat(document.getElementById('stress_level').value),
                family_support: parseFloat(document.getElementById('family_support').value),
                part_time_job_hours: parseFloat(document.getElementById('part_time_job_hours').value)
            };

            showLoading();

            try {
                const response = await fetch('/api/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify(formData)
                });

                const data = await response.json();

                if (response.ok) {
                    showResults(data);
                } else {
                    showError(data.error || 'An error occurred');
                    document.getElementById('loadingCard').classList.add('hidden');
                    document.getElementById('placeholderCard').classList.remove('hidden');
                }
            } catch (error) {
                showError('Network error: ' + error.message);
                document.getElementById('loadingCard').classList.add('hidden');
                document.getElementById('placeholderCard').classList.remove('hidden');
            }
        });
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    """Serve the main application"""
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/predict', methods=['POST'])
def predict_gpa():
    """Predict student's next semester GPA based on current profile"""
    try:
        # Get JSON data from request
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['study_hours', 'attendance_rate', 'current_gpa', 
                          'sleep_hours', 'extracurricular_hours', 'stress_level',
                          'family_support', 'part_time_job_hours']
        
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Validate data types and ranges
        try:
            student_data = {
                'study_hours': float(data['study_hours']),
                'attendance_rate': float(data['attendance_rate']),
                'current_gpa': float(data['current_gpa']),
                'sleep_hours': float(data['sleep_hours']),
                'extracurricular_hours': float(data['extracurricular_hours']),
                'stress_level': float(data['stress_level']),
                'family_support': float(data['family_support']),
                'part_time_job_hours': float(data['part_time_job_hours'])
            }
        except (ValueError, TypeError):
            return jsonify({'error': 'All fields must be numeric values'}), 400
        
        # Validate ranges
        if not (0 <= student_data['study_hours'] <= 24):
            return jsonify({'error': 'Study hours must be between 0 and 24'}), 400
        if not (0 <= student_data['attendance_rate'] <= 100):
            return jsonify({'error': 'Attendance rate must be between 0 and 100'}), 400
        if not (1.0 <= student_data['current_gpa'] <= 4.0):
            return jsonify({'error': 'Current GPA must be between 1.0 and 4.0'}), 400
        if not (0 <= student_data['sleep_hours'] <= 24):
            return jsonify({'error': 'Sleep hours must be between 0 and 24'}), 400
        if not (0 <= student_data['extracurricular_hours'] <= 24):
            return jsonify({'error': 'Extracurricular hours must be between 0 and 24'}), 400
        if not (1 <= student_data['stress_level'] <= 10):
            return jsonify({'error': 'Stress level must be between 1 and 10'}), 400
        if not (1 <= student_data['family_support'] <= 10):
            return jsonify({'error': 'Family support must be between 1 and 10'}), 400
        if not (0 <= student_data['part_time_job_hours'] <= 40):
            return jsonify({'error': 'Part-time job hours must be between 0 and 40'}), 400
        
        # Make prediction
        predicted_gpa = predictor.predict(student_data)
        
        # Get feature importance for explanation
        feature_importance = predictor.get_feature_importance()
        
        return jsonify({
            'predicted_gpa': round(float(predicted_gpa[0]), 2),
            'input_data': student_data,
            'feature_importance': dict(feature_importance[:6]),  # Top 6 features
            'model_performance': {
                'message': 'Prediction based on Future Academic Performance model',
                'target': 'Next Semester GPA',
                'features_used': len(predictor.all_feature_names)
            },
            'recommendation': get_gpa_recommendation(float(predicted_gpa[0]), student_data)
        })
        
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

def get_gpa_recommendation(predicted_gpa, student_data):
    """Generate personalized recommendations based on prediction"""
    recommendations = []
    
    if predicted_gpa < 2.5:
        recommendations.append("🚨 Consider seeking academic support services")
        if student_data['study_hours'] < 4:
            recommendations.append("📚 Increase daily study time to at least 4-5 hours")
        if student_data['attendance_rate'] < 80:
            recommendations.append("📅 Improve class attendance (currently below 80%)")
            
    elif predicted_gpa < 3.0:
        recommendations.append("📈 Good foundation - small improvements can make a big difference")
        if student_data['stress_level'] > 7:
            recommendations.append("😌 Consider stress management techniques")
            
    elif predicted_gpa < 3.5:
        recommendations.append("👍 On track for solid performance")
        recommendations.append("⭐ Focus on maintaining current good habits")
        
    else:
        recommendations.append("🌟 Excellent predicted performance!")
        recommendations.append("🎯 Consider challenging yourself with advanced coursework")
    
    # General recommendations
    if student_data['sleep_hours'] < 6:
        recommendations.append("😴 Prioritize getting 7-8 hours of sleep")
    if student_data['part_time_job_hours'] > 20:
        recommendations.append("⚖️ Consider reducing work hours to focus on academics")
        
    return recommendations

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get information about the trained model"""
    try:
        if not predictor or not predictor.is_trained:
            return jsonify({'error': 'Model not trained yet'}), 400
        
        feature_importance = predictor.get_feature_importance()
        
        return jsonify({
            'model_type': 'Linear Regression',
            'features_count': len(predictor.all_feature_names),
            'feature_names': predictor.all_feature_names,
            'feature_importance': dict(feature_importance),
            'input_features': predictor.feature_names,
            'engineered_features': [f for f in predictor.all_feature_names if f not in predictor.feature_names]
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to get model info: {str(e)}'}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'message': 'Student Score Predictor API',
        'status': 'running',
        'model_loaded': predictor is not None and predictor.is_trained
    })

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Initialize model on startup
    print("🎓 Initializing Future Academic Performance Predictor...")
    initialize_model()
    
    # Run the Flask app
    print("🚀 Starting Future Academic Performance Predictor application...")
    print("📊 Application will be available at: http://localhost:5000")
    print("🎯 Predict next semester GPA based on current student profile")
    
    app.run(debug=True, host='0.0.0.0', port=5000)