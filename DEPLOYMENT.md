# Deployment Guide - Integrated Application

## 🚀 Quick Start (Recommended)

### Windows - Super Easy
```batch
# Double-click start.bat or run in command prompt:
start.bat
```

### Any Operating System
```bash
python run.py
```

## 📋 Manual Deployment Options

## Option 1: Local Development

### Single Command Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Generate data and train model
python generate_data.py
python train_model.py

# Run integrated application
python app.py
```

**Access:** http://localhost:5000

## Option 2: Production Deployment

### Using Gunicorn (Linux/Mac)
```bash
# Install production server
pip install gunicorn

# Run with multiple workers
gunicorn -w 4 -b 0.0.0.0:5000 app:app --timeout 120
```

### Using Waitress (Windows/Cross-platform)
```bash
# Install Waitress
pip install waitress

# Run production server
waitress-serve --host=0.0.0.0 --port=5000 app:app
```

## Option 3: Docker Deployment

### Create Dockerfile
```dockerfile
FROM python:3.9-slim

WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Create necessary directories
RUN mkdir -p data models static

# Generate data and train model
RUN python generate_data.py
RUN python train_model.py

# Expose port
EXPOSE 5000

# Run application
CMD ["python", "app.py"]
```

### Build and Run Docker Container
```bash
# Build image
docker build -t student-score-predictor .

# Run container
docker run -p 5000:5000 student-score-predictor
```

## Option 4: Cloud Deployment

### Heroku
1. Create `Procfile`:
```
web: python app.py
```

2. Create `runtime.txt`:
```
python-3.9.18
```

3. Deploy:
```bash
heroku create your-app-name
git push heroku main
```

### AWS EC2
```bash
# On EC2 instance
sudo yum update -y
sudo yum install -y python3 python3-pip
git clone your-repo
cd student-score-predictor
pip3 install -r requirements.txt
python3 run.py
```

### Google Cloud Platform
```bash
# Create app.yaml
runtime: python39

# Deploy
gcloud app deploy
```