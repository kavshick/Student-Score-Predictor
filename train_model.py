import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

class FutureAcademicPredictor:
    def __init__(self):
        self.model = LinearRegression()
        self.scaler = StandardScaler()
        self.feature_names = ['study_hours', 'attendance_rate', 'current_gpa', 
                             'sleep_hours', 'extracurricular_hours', 'stress_level',
                             'family_support', 'part_time_job_hours']
        self.is_trained = False
        
    def load_data(self, file_path):
        """Load the student dataset"""
        self.data = pd.read_csv(file_path)
        print(f"📊 Academic prediction data loaded successfully. Shape: {self.data.shape}")
        return self.data
    
    def prepare_features(self, data, include_target=True):
        """Prepare and engineer features for future GPA prediction"""
        X = data[self.feature_names].copy()
        
        # Feature engineering for academic prediction
        X['academic_balance'] = X['study_hours'] / (X['part_time_job_hours'] + 1)  # Study vs work balance
        X['stress_management'] = (10 - X['stress_level']) * (X['sleep_hours'] / 8)  # Low stress + good sleep
        X['support_efficiency'] = X['family_support'] * (X['attendance_rate'] / 100)  # Support + attendance
        X['gpa_momentum'] = X['current_gpa'] * (X['study_hours'] / 5)  # GPA trend with effort
        X['wellness_score'] = (X['sleep_hours'] / 8) * ((10 - X['stress_level']) / 10)  # Overall wellness
        
        if include_target and 'next_semester_gpa' in data.columns:
            y = data['next_semester_gpa'].copy()
            return X, y
        else:
            return X, None
    
    def train(self, X, y, test_size=0.2, random_state=42):
        """Train the linear regression model"""
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Scale the features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train the model
        self.model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_train_pred = self.model.predict(X_train_scaled)
        y_test_pred = self.model.predict(X_test_scaled)
        
        # Calculate metrics
        train_metrics = {
            'mse': mean_squared_error(y_train, y_train_pred),
            'rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            'mae': mean_absolute_error(y_train, y_train_pred),
            'r2': r2_score(y_train, y_train_pred)
        }
        
        test_metrics = {
            'mse': mean_squared_error(y_test, y_test_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
            'mae': mean_absolute_error(y_test, y_test_pred),
            'r2': r2_score(y_test, y_test_pred)
        }
        
        self.is_trained = True
        
        # Store feature names with engineered features
        self.all_feature_names = X.columns.tolist()
        
        return train_metrics, test_metrics, X_test, y_test, y_test_pred
    
    def get_feature_importance(self):
        """Get feature importance from linear regression coefficients"""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        importance = abs(self.model.coef_)
        feature_importance = dict(zip(self.all_feature_names, importance))
        return sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    
    def predict(self, input_data):
        """Make prediction for new data"""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        # If input is a dict, convert to DataFrame
        if isinstance(input_data, dict):
            input_df = pd.DataFrame([input_data])
        else:
            input_df = input_data.copy()
        
        # Engineer features
        X_engineered, _ = self.prepare_features(input_df, include_target=False)
        
        # Scale features
        X_scaled = self.scaler.transform(X_engineered)
        
        # Make prediction
        prediction = self.model.predict(X_scaled)
        return np.clip(prediction, 0, 100)  # Ensure scores are within 0-100 range
    
    def save_model(self, model_dir='models'):
        """Save the trained model and scaler"""
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
        
        joblib.dump(self.model, f'{model_dir}/linear_regression_model.pkl')
        joblib.dump(self.scaler, f'{model_dir}/scaler.pkl')
        
        # Save feature names
        with open(f'{model_dir}/feature_names.txt', 'w') as f:
            f.write(','.join(self.all_feature_names))
        
        print(f"Model saved to {model_dir}/")
    
    def load_model(self, model_dir='models'):
        """Load a previously trained model"""
        self.model = joblib.load(f'{model_dir}/linear_regression_model.pkl')
        self.scaler = joblib.load(f'{model_dir}/scaler.pkl')
        
        # Load feature names
        with open(f'{model_dir}/feature_names.txt', 'r') as f:
            self.all_feature_names = f.read().split(',')
        
        self.is_trained = True
        print(f"Model loaded from {model_dir}/")

def plot_results(y_true, y_pred, title="Future GPA Predictions vs Actual"):
    """Plot prediction results"""
    plt.figure(figsize=(10, 6))
    
    plt.subplot(1, 2, 1)
    plt.scatter(y_true, y_pred, alpha=0.6)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    plt.xlabel('Actual Next Semester GPA')
    plt.ylabel('Predicted Next Semester GPA')
    plt.title(f'{title} - Scatter Plot')
    
    plt.subplot(1, 2, 2)
    residuals = y_true - y_pred
    plt.scatter(y_pred, residuals, alpha=0.6)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted GPA')
    plt.ylabel('Residuals')
    plt.title(f'{title} - Residuals')
    
    plt.tight_layout()
    plt.savefig('models/gpa_prediction_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main training function for future academic performance prediction"""
    # Initialize predictor
    predictor = FutureAcademicPredictor()
    
    # Load data
    data = predictor.load_data('data/student_academic_prediction.csv')
    
    # Prepare features
    X, y = predictor.prepare_features(data)
    
    print(f"✨ Features shape: {X.shape}")
    print(f"🎯 Target shape: {y.shape}")
    print(f"📊 Feature names: {X.columns.tolist()}")
    
    # Train model
    train_metrics, test_metrics, X_test, y_test, y_test_pred = predictor.train(X, y)
    
    # Print results
    print("\n" + "="*50)
    print("🎓 FUTURE ACADEMIC PERFORMANCE PREDICTION RESULTS")
    print("="*50)
    print(f"📈 Training R²: {train_metrics['r2']:.4f}")
    print(f"📈 Training RMSE: {train_metrics['rmse']:.4f} GPA points")
    print(f"📈 Training MAE: {train_metrics['mae']:.4f} GPA points")
    
    print(f"\n🎯 Test R²: {test_metrics['r2']:.4f}")
    print(f"🎯 Test RMSE: {test_metrics['rmse']:.4f} GPA points")
    print(f"🎯 Test MAE: {test_metrics['mae']:.4f} GPA points")
    
    # Feature importance
    print("\n" + "="*40)
    print("🔍 FEATURE IMPORTANCE FOR FUTURE GPA")
    print("="*40)
    for feature, importance in predictor.get_feature_importance():
        print(f"📊 {feature}: {importance:.4f}")
    
    # Save model
    predictor.save_model()
    
    # Plot results
    plot_results(y_test, y_test_pred, "Future GPA Prediction - Test Set")
    
    # Example prediction
    print("\n" + "="*40)
    print("🎯 EXAMPLE FUTURE GPA PREDICTION")
    print("="*40)
    sample_student = {
        'study_hours': 6.5,
        'attendance_rate': 90.0,
        'current_gpa': 3.2,
        'sleep_hours': 7.5,
        'extracurricular_hours': 3.0,
        'stress_level': 4.0,
        'family_support': 8.0,
        'part_time_job_hours': 10.0
    }
    
    predicted_gpa = predictor.predict(sample_student)
    print(f"📝 Sample student profile: {sample_student}")
    print(f"🎯 Predicted next semester GPA: {predicted_gpa[0]:.2f}")
    
    if predicted_gpa[0] >= 3.5:
        print("✅ Excellent prediction! Student likely to maintain high performance.")
    elif predicted_gpa[0] >= 3.0:
        print("👍 Good prediction! Student on track for solid academic performance.")
    elif predicted_gpa[0] >= 2.5:
        print("⚠️  Moderate prediction. Student may need additional support.")
    else:
        print("🚨 Concerning prediction. Student may need significant intervention.")
    
    print("\n💡 This model predicts FUTURE academic performance based on current habits!")
    print("   Use it to identify students who may need early intervention or support.")

if __name__ == "__main__":
    main()