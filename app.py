import os
import shutil
import numpy as np
import cv2
from flask import Flask, render_template, request, redirect, url_for, flash
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename
from flask_sqlalchemy import SQLAlchemy
from flask_login import (
    LoginManager, UserMixin, login_user,
    login_required, logout_user, current_user
)
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///site.db'
app.config['SECRET_KEY'] = 'your_secret_key_here'  # Change to a secure random key
app.config['UPLOAD_FOLDER'] = 'uploads'
STATIC_FOLDER = 'static'

# Initialize DB and Login Manager
db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'  # Redirect to login for @login_required

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# User and Upload models
class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)
    uploads = db.relationship('UploadRecord', backref='user', lazy=True)

class UploadRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    image_filename = db.Column(db.String(150), nullable=False)
    predicted_class = db.Column(db.String(50), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    timestamp = db.Column(db.DateTime, nullable=False, default=db.func.current_timestamp())
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)

# Load ML model and classes
model = load_model('crop_disease_model.h5')
class_names = ['Tomato_Bacterial_spot', 'Tomato_Early_blight', 'Tomato_healthy', 'Tomato_Late_blight', 'Tomato_Target_Spot']
IMG_SIZE = 128

disease_info = {
    'Tomato_Bacterial_spot': {
        'description': 'Bacterial spot causes small dark spots on leaves...',
        'recommendations': [
            'Use disease-free seeds',
            'Apply copper-based fungicides',
            'Remove infected plants promptly',
            'Avoid overhead irrigation'
        ]
    },
    'Tomato_Early_blight': {
        'description': 'Early blight is characterized by concentric rings on leaves...',
        'recommendations': [
            'Rotate crops regularly',
            'Use resistant varieties',
            'Apply fungicides as preventive measure',
            'Maintain proper spacing for airflow'
        ]
    },
    'Tomato_healthy': {
        'description': 'The plant shows no signs of disease.',
        'recommendations': [
            'Maintain good agricultural practices',
            'Regularly monitor plants',
            'Prevent stress by adequate watering and nutrition'
        ]
    },
    'Tomato_Late_blight': {
        'description': 'Late blight causes water-soaked lesions on leaves and stems...',
        'recommendations': [
            'Remove and destroy infected foliage',
            'Avoid working when foliage is wet',
            'Apply fungicides regularly',
            'Plant resistant varieties if available'
        ]
    },
    'Tomato_Target_Spot': {
        'description': 'Target spot displays concentric rings resembling a target...',
        'recommendations': [
            'Improve drainage and reduce humidity',
            'Timely fungicide applications',
            'Sanitize tools and avoid working in wet conditions',
            'Remove crop debris after harvest'
        ]
    }
}

# Ensure folders exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)

def preprocess_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username'].strip()
        password = request.form['password']
        if not username or not password:
            flash('Please enter username and password', 'danger')
            return redirect(url_for('register'))
        if User.query.filter_by(username=username).first():
            flash('Username already taken', 'danger')
            return redirect(url_for('register'))
        hashed_password = generate_password_hash(password)
        new_user = User(username=username, password_hash=hashed_password)
        db.session.add(new_user)
        db.session.commit()
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username'].strip()
        password = request.form['password']
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password_hash, password):
            login_user(user)
            flash('Logged in successfully.', 'success')
            next_page = request.args.get('next')
            return redirect(next_page or url_for('upload_predict'))
        else:
            flash('Invalid username or password', 'danger')
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

@app.route('/', methods=['GET', 'POST'])
@login_required
def upload_predict():
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('upload.html', message="No file part")
        file = request.files['file']
        if file.filename == '':
            return render_template('upload.html', message="No file selected")
        filename = secure_filename(file.filename)
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(upload_path)
        static_path = os.path.join(STATIC_FOLDER, filename)
        shutil.copy(upload_path, static_path)
        img = preprocess_image(upload_path)
        preds = model.predict(img)
        class_idx = np.argmax(preds)
        confidence = preds[0][class_idx]
        predicted_class = class_names[class_idx]
        info = disease_info.get(predicted_class, {})
        description = info.get('description', 'No information available.')
        recommendations = info.get('recommendations', [])
        record = UploadRecord(
            image_filename=filename,
            predicted_class=predicted_class,
            confidence=confidence * 100,
            user=current_user
        )
        db.session.add(record)
        db.session.commit()
        return render_template('result.html',
                               filename=filename,
                               prediction=predicted_class,
                               confidence=confidence * 100,
                               description=description,
                               recommendations=recommendations)
    return render_template('upload.html')

@app.route('/history')
@login_required
def history():
    user_uploads = UploadRecord.query.filter_by(user_id=current_user.id).order_by(UploadRecord.timestamp.desc()).all()
    return render_template('history.html', uploads=user_uploads)

if __name__ == '__main__':
    with app.app_context():
        db.create_all()  # Create tables if they don't exist
    app.run(debug=True)
