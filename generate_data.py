import pandas as pd
import numpy as np
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_student_data(n_samples=1000):
    """
    Generate synthetic student data for FUTURE ACADEMIC PERFORMANCE prediction
    
    Features: study_hours, attendance_rate, current_gpa, sleep_hours, extracurricular_hours,
             stress_level, family_support, part_time_job_hours
    Target: next_semester_gpa (predicting future performance)
    """
    
    # Generate features with realistic distributions
    study_hours = np.random.normal(5, 2, n_samples)  # Average 5 hours, std 2
    study_hours = np.clip(study_hours, 0, 12)  # Cap at 12 hours
    
    attendance_rate = np.random.beta(8, 2, n_samples) * 100  # Skewed towards higher attendance
    attendance_rate = np.clip(attendance_rate, 0, 100)
    
    # Current GPA (what they have achieved so far)
    current_gpa = np.random.normal(3.0, 0.8, n_samples)  # Average 3.0 GPA, std 0.8
    current_gpa = np.clip(current_gpa, 1.0, 4.0)
    
    sleep_hours = np.random.normal(7, 1.5, n_samples)  # Average 7 hours sleep
    sleep_hours = np.clip(sleep_hours, 4, 12)
    
    extracurricular_hours = np.random.exponential(2, n_samples)  # Exponential distribution
    extracurricular_hours = np.clip(extracurricular_hours, 0, 8)
    
    # New realistic features for academic prediction
    stress_level = np.random.normal(5, 2, n_samples)  # 1-10 scale
    stress_level = np.clip(stress_level, 1, 10)
    
    family_support = np.random.normal(7, 2, n_samples)  # 1-10 scale
    family_support = np.clip(family_support, 1, 10)
    
    part_time_job_hours = np.random.exponential(1.5, n_samples)  # Part-time work
    part_time_job_hours = np.clip(part_time_job_hours, 0, 30)
    
    # Generate FUTURE GPA (next semester prediction) with realistic relationships
    next_semester_gpa = (
        current_gpa * 0.7 +  # Strong correlation with current performance
        (study_hours / 10) * 0.8 +  # More study helps
        (attendance_rate / 100) * 0.6 +  # Good attendance matters
        (8 - abs(sleep_hours - 7.5)) / 8 * 0.3 +  # Optimal sleep
        (extracurricular_hours * 0.05) +  # Small positive effect
        (family_support / 10) * 0.4 +  # Support helps
        ((10 - stress_level) / 10) * 0.3 +  # Less stress is better
        (part_time_job_hours / -30) * 0.2 +  # Too much work hurts
        np.random.normal(0, 0.3, n_samples)  # Add realistic noise
    )
    
    # Ensure GPA stays in valid range
    next_semester_gpa = np.clip(next_semester_gpa, 1.0, 4.0)
    
    # Create DataFrame
    data = pd.DataFrame({
        'study_hours': np.round(study_hours, 2),
        'attendance_rate': np.round(attendance_rate, 2),
        'current_gpa': np.round(current_gpa, 2),
        'sleep_hours': np.round(sleep_hours, 2),
        'extracurricular_hours': np.round(extracurricular_hours, 2),
        'stress_level': np.round(stress_level, 1),
        'family_support': np.round(family_support, 1),
        'part_time_job_hours': np.round(part_time_job_hours, 1),
        'next_semester_gpa': np.round(next_semester_gpa, 2)
    })
    
    return data

if __name__ == "__main__":
    # Generate data
    df = generate_student_data(1000)
    
    # Save to CSV
    df.to_csv('data/student_academic_prediction.csv', index=False)
    
    print("📊 Future Academic Performance Dataset Generated!")
    print(f"Shape: {df.shape}")
    print("\n📋 Sample Data (First 5 students):")
    print(df.head())
    
    print("\n📈 Dataset Statistics:")
    print(df.describe())
    
    print(f"\n💾 Dataset saved to: data/student_academic_prediction.csv")
    print("\n🎯 Target Variable: next_semester_gpa (Predicting future GPA based on current habits)")
    
    # Show correlation with target
    print("\n🔗 Feature Correlations with Future GPA:")
    correlations = df.corr()['next_semester_gpa'].sort_values(ascending=False)
    for feature, corr in correlations.items():
        if feature != 'next_semester_gpa':
            print(f"   {feature}: {corr:.3f}")
    
    print("\n✨ This model predicts a student's FUTURE academic performance!")
    print("   Use current habits and circumstances to forecast next semester GPA.")