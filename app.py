from flask import Flask, render_template, request, redirect, url_for, flash, send_file, session
import os
import cv2
import numpy as np
import pandas as pd
import joblib
import mediapipe as mp
from datetime import datetime
from flask_bcrypt import Bcrypt
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from flask_sqlalchemy import SQLAlchemy
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from flask_mail import Mail, Message
from itsdangerous import URLSafeTimedSerializer
from io import BytesIO

app = Flask(__name__)
# Add session configuration
app.config['SESSION_TYPE'] = 'filesystem'
app.secret_key = 'your_secret_key_123'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['PROFILE_FOLDER'] = 'static/profiles'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///autism_system.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Email Configuration
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USERNAME'] = 'sunitasnk2708@gmail.com' # Replace with your email
app.config['MAIL_PASSWORD'] = 'yhnm tnhe vawx dimq'    # Replace with your app password
mail = Mail(app)
s = URLSafeTimedSerializer(app.secret_key)

# Models
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    role = db.Column(db.String(20), default='user') # 'admin' or 'user'
    is_approved = db.Column(db.Boolean, default=False)
    profile_pic = db.Column(db.String(100), default='default_profile.png')
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    predictions = db.relationship('Prediction', backref='author', lazy=True)
    notifications = db.relationship('Notification', backref='receiver', lazy=True)

    def get_reset_token(self):
        return s.dumps(self.email, salt='password-reset-salt')

    @staticmethod
    def verify_reset_token(token, expires_sec=1800):
        try:
            email = s.loads(token, salt='password-reset-salt', max_age=expires_sec)
        except:
            return None
        return User.query.filter_by(email=email).first()

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    filename = db.Column(db.String(100))
    label = db.Column(db.String(50))
    confidence = db.Column(db.String(20))
    diet = db.Column(db.Text)
    exercise = db.Column(db.Text)
    medical = db.Column(db.Text)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    puzzle_score = db.Column(db.Integer, default=0)

    @property
    def risk_level(self):
        # Determine risk based on Label and Confidence
        if self.label == "Non-Autistic":
            return "Low"
        
        # Parse confidence "XX.XX%" -> float
        try:
            val = float(self.confidence.replace('%', ''))
        except:
            return "Medium" # Fallback
            
        if val > 75:
            return "High"
        else:
            return "Medium"


class Notification(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    message = db.Column(db.Text, nullable=False)
    is_read = db.Column(db.Boolean, default=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

class ContactQuery(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100))
    email = db.Column(db.String(100))
    subject = db.Column(db.String(200))
    message = db.Column(db.Text)
    status = db.Column(db.String(20), default='Pending') # 'Pending', 'Resolved'
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

# Load trained model
clf = joblib.load("autism_model.pkl")

# Initialize MediaPipe FaceMesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        
        if User.query.filter_by(username=username).first() or User.query.filter_by(email=email).first():
            flash("Username or Email already exists!", "danger")
            return redirect(url_for('signup'))

        hashed_pw = bcrypt.generate_password_hash(password).decode('utf-8')
        new_user = User(username=username, email=email, password=hashed_pw, is_approved=False)
        db.session.add(new_user)
        db.session.commit()
        flash("Registration successful! Wait for admin approval.", "info")
        return redirect(url_for('login'))
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
        
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username=username).first()
        
        if user and bcrypt.check_password_hash(user.password, password):
            if not user.is_approved and user.role != 'admin':
                flash("Your account is pending admin approval.", "warning")
                return redirect(url_for('login'))
            login_user(user)
            return redirect(url_for('dashboard'))
        flash("Invalid credentials!", "danger")
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    if current_user.role == 'admin':
        total_users = User.query.filter(User.role != 'admin').count()
        pending_users = User.query.filter_by(is_approved=False, role='user').count()
        total_tests = Prediction.query.count()
        contact_queries = ContactQuery.query.filter_by(status='Pending').count()
        users = User.query.filter(User.role != 'admin').all()
        return render_template('admin_dashboard.html', 
                             total_users=total_users, 
                             pending_users=pending_users,
                             total_tests=total_tests,
                             contact_queries=contact_queries,
                             users=users)
    unread_notifs = Notification.query.filter_by(user_id=current_user.id, is_read=False).count()
    total_tests = Prediction.query.filter_by(user_id=current_user.id).count()
    return render_template('dashboard.html', unread_notifs=unread_notifs, total_tests=total_tests)

@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    if request.method == 'POST':
        current_user.username = request.form['username']
        current_user.email = request.form['email']
        
        if 'profile_pic' in request.files:
            file = request.files['profile_pic']
            if file and file.filename != '':
                filename = f"user_{current_user.id}_{file.filename}"
                file.save(os.path.join(app.config['PROFILE_FOLDER'], filename))
                current_user.profile_pic = filename
        
        if request.form.get('new_password'):
            current_user.password = bcrypt.generate_password_hash(request.form['new_password']).decode('utf-8')
            
        db.session.commit()
        flash("Profile updated successfully!", "success")
        return redirect(url_for('profile'))
    return render_template('profile.html')

@app.route('/exam')
@login_required
def exam():
    return render_template('exam.html')

@app.route('/submit_exam', methods=['POST'])
@login_required
def submit_exam():
    score = request.form.get('score', 0)
    try:
        session['exam_score'] = int(score)
    except:
        session['exam_score'] = 0
    return redirect(url_for('predict'))

@app.route('/predict', methods=['GET', 'POST'])

@login_required
def predict():
    if request.method == 'POST':
        if not current_user.is_approved and current_user.role != 'admin':
            flash("Account not approved.", "danger")
            return redirect(url_for('dashboard'))

        if 'file' not in request.files:
            return redirect(request.url)

        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)

        if file:
            filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename}"
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)

            img = cv2.imread(file_path)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)

            if not result.multi_face_landmarks:
                label = "No face detected"
                confidence = "N/A"
                diet = exercise = medical = "N/A"
            else:
                face_landmarks = result.multi_face_landmarks[0]
                landmarks = [(lm.x, lm.y, lm.z) for lm in face_landmarks.landmark]
                flat = np.array(landmarks).flatten().reshape(1, -1)

                expected_length = clf.n_features_in_
                current_length = flat.shape[1]
                if current_length < expected_length:
                    flat = np.pad(flat, ((0, 0), (0, expected_length - current_length)), 'constant')
                elif current_length > expected_length:
                    flat = flat[:, :expected_length]

                prediction = clf.predict(flat)[0]
                confidence_score = clf.predict_proba(flat)[0][prediction]
                label = "Autistic" if prediction == 1 else "Non-Autistic"
                confidence = f"{confidence_score:.2%}"

                # --- LOGICAL CORERECTION ---
                exam_score = session.get('exam_score')
                print(f"DEBUG: Raw Model Label: {label}, Confidence: {confidence_score:.2f}, Exam Score: {exam_score}")

                # Calculate probabilities for the "Autistic" class
                # Model P(Autistic)
                p_face_autistic = confidence_score if label == "Autistic" else (1.0 - confidence_score)
                
                if exam_score is not None:
                    # Exam P(Autistic) - lower score means higher autism likelihood
                    p_exam_autistic = (100 - exam_score) / 100.0
                    
                    # Balanced Weighting (50/50)
                    final_p = (p_face_autistic * 0.5) + (p_exam_autistic * 0.5)
                    
                    final_label = "Autistic" if final_p > 0.5 else "Non-Autistic"
                    confidence = f"{final_p if final_label == 'Autistic' else (1.0 - final_p):.2%}"
                    
                    session['debug_logic'] = f"Final: {final_label} | Logic: 50/50 Weighted"
                else:
                    # No exam taken -> rely 100% on face analysis
                    final_label = label
                    confidence = f"{confidence_score:.2%}"
                    session['debug_logic'] = f"Final: {final_label} | Logic: Face Only (No Exam)"
                
                # Debug Storage
                session['debug_raw_label'] = f"{label} (Original)"
                session['debug_model_conf'] = f"{confidence_score:.4f}"
                
                label = final_label

                if label == "Autistic":
                    diet = "Focus on a balanced GFCF (Gluten-Free, Casein-Free) diet, rich in Omega-3 (fish oil) and probiotics."
                    exercise = "Incorporate structured sensory-friendly activities, swimming, or yoga to improve motor coordination."
                    medical = "Consult a developmental pediatrician or child psychologist for early intervention and behavioral therapy."
                else:
                    diet = "Maintain a standard healthy balanced diet with plenty of fruits, vegetables, and whole grains."
                    exercise = "Regular physical activity like sports or outdoor play for overall development."
                    medical = "Routine check-ups are recommended for general health maintenance."

            # Save to DB
            exam_score = session.get('exam_score', 0)
            pred = Prediction(user_id=current_user.id, filename=filename, label=label, 
                              confidence=confidence, diet=diet, exercise=exercise, medical=medical,
                              puzzle_score=exam_score)
            db.session.add(pred)
            db.session.commit()

            return render_template('result.html', label=label, confidence=confidence, 
                                   image_url=url_for('static', filename='uploads/' + filename),
                                   diet=diet, exercise=exercise, medical=medical, pred_id=pred.id)
    return render_template('predict.html')

@app.route('/history')
@login_required
def history():
    if current_user.role == 'admin':
        records = Prediction.query.order_by(Prediction.timestamp.desc()).all()
    else:
        records = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.timestamp.desc()).all()
    return render_template('history.html', history=records)

@app.route('/download_pdf/<int:pred_id>')
@login_required
def download_pdf(pred_id):
    pred = Prediction.query.get_or_404(pred_id)
    if current_user.role != 'admin' and pred.user_id != current_user.id:
        return "Unauthorized", 403

    buffer = BytesIO()
    p = canvas.Canvas(buffer, pagesize=letter)
    p.setFont("Helvetica-Bold", 16)
    p.drawString(100, 750, "Autism Detection Report")
    p.line(100, 740, 500, 740)
    
    p.setFont("Helvetica", 12)
    p.drawString(100, 700, f"Patient: {pred.author.username}")
    p.drawString(100, 680, f"Date: {pred.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
    p.drawString(100, 660, f"Result: {pred.label}")
    p.drawString(100, 640, f"Confidence: {pred.confidence}")
    
    p.setFont("Helvetica-Bold", 14)
    p.drawString(100, 600, "AI Recommendations:")
    
    p.setFont("Helvetica-Bold", 12)
    p.drawString(100, 570, "1. Diet:")
    p.setFont("Helvetica", 11)
    p.drawString(120, 555, pred.diet[:80]) # Simple wrapping for demo
    
    p.setFont("Helvetica-Bold", 12)
    p.drawString(100, 530, "2. Exercise:")
    p.setFont("Helvetica", 11)
    p.drawString(120, 515, pred.exercise[:80])
    
    p.setFont("Helvetica-Bold", 12)
    p.drawString(100, 490, "3. Medical Consultation:")
    p.setFont("Helvetica", 11)
    p.drawString(120, 475, pred.medical[:80])
    
    p.showPage()
    p.save()
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name=f"report_{pred_id}.pdf", mimetype='application/pdf')

# Admin Specific Routes
@app.route('/admin/users')
@login_required
def manage_users():
    if current_user.role != 'admin': return redirect(url_for('dashboard'))
    users = User.query.filter(User.role != 'admin').all()
    return render_template('manage_users.html', users=users)

@app.route('/admin/approve/<int:user_id>')
@login_required
def approve_user(user_id):
    if current_user.role != 'admin': return redirect(url_for('dashboard'))
    user = User.query.get(user_id)
    if user:
        user.is_approved = True
        db.session.commit()
    return redirect(url_for('manage_users'))

@app.route('/admin/send_notif', methods=['POST'])
@login_required
def send_notif():
    if current_user.role != 'admin': return redirect(url_for('dashboard'))
    user_id = request.form['user_id']
    message = request.form['message']
    notif = Notification(user_id=user_id, message=message)
    db.session.add(notif)
    db.session.commit()
    flash("Notification sent!", "success")
    return redirect(url_for('manage_users'))

@app.route('/admin/queries')
@login_required
def view_queries():
    if current_user.role != 'admin': return redirect(url_for('dashboard'))
    queries = ContactQuery.query.order_by(ContactQuery.timestamp.desc()).all()
    return render_template('manage_queries.html', queries=queries)

@app.route('/admin/resolve_query/<int:query_id>', methods=['POST'])
@login_required
def resolve_query(query_id):
    if current_user.role != 'admin': return redirect(url_for('dashboard'))
    query = ContactQuery.query.get(query_id)
    if query:
        feedback = request.form.get('feedback')
        query.status = 'Resolved'
        db.session.commit()
        
        # Send resolution email
        msg = Message(f'Response to your query: {query.subject}', 
                      sender='your-email@gmail.com', 
                      recipients=[query.email])
        msg.body = f'''Hello {query.name},

An administrator has reviewed and resolved your support query.

Your Query:
{query.message}

Admin Response:
{feedback}

Thank you for reaching out to us.
Best regards,
The Autism Detection Team'''
        try:
            mail.send(msg)
            flash("Query resolved and feedback sent to user via email!", "success")
        except Exception as e:
            flash("Query marked as resolved, but email delivery failed.", "warning")
            print(f"Mail error: {e}")
            
    return redirect(url_for('view_queries'))

@app.route('/notifications')
@login_required
def view_notifications():
    notifications = Notification.query.filter_by(user_id=current_user.id).order_by(Notification.timestamp.desc()).all()
    return render_template('notifications.html', notifications=notifications)

@app.route('/contact', methods=['POST'])
def contact():
    name = request.form['name']
    email = request.form['email']
    subject = request.form['subject']
    message = request.form['message']
    query = ContactQuery(name=name, email=email, subject=subject, message=message)
    db.session.add(query)
    db.session.commit()
    flash("Message sent! We will get back to you soon.", "success")
    return redirect(url_for('index', _anchor='contact'))

@app.route('/forgot_password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        email = request.form['email']
        user = User.query.filter_by(email=email).first()
        if user:
            token = user.get_reset_token()
            msg = Message('Password Reset Request', sender='your-email@gmail.com', recipients=[user.email])
            msg.body = f'''To reset your password, visit the following link:
{url_for('reset_password', token=token, _external=True)}

If you did not make this request then simply ignore this email and no changes will be made.
'''
            try:
                mail.send(msg)
                flash("An email has been sent with instructions to reset your password.", "info")
                return redirect(url_for('login'))
            except Exception as e:
                flash("Error sending email. Please check your SMTP configuration.", "danger")
                print(f"Mail error: {e}")
        else:
            flash("Email not found!", "danger")
    return render_template('forgot_password.html')

@app.route('/reset_password/<token>', methods=['GET', 'POST'])
def reset_password(token):
    user = User.verify_reset_token(token)
    if user is None:
        flash("That is an invalid or expired token", "warning")
        return redirect(url_for('forgot_password'))
    
    if request.method == 'POST':
        new_password = request.form['password']
        user.password = bcrypt.generate_password_hash(new_password).decode('utf-8')
        db.session.commit()
        flash("Your password has been updated! You can now log in.", "success")
        return redirect(url_for('login'))
    return render_template('reset_token.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_msg = request.json.get('message')
    api_key = "AIzaSyAWqQ_We2msmEcn2NCc2qqIjxQs4A2RoqM" # Placeholder for user to fill
    if not user_msg:
        return {"error": "No message provided"}, 400
    
    # Simple mock response if kit isn't installed, otherwise use requests
    import requests
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent?key={api_key}"
        payload = {"contents": [{"parts": [{"text": user_msg}]}]}
        response = requests.post(url, json=payload)
        data = response.json()
        bot_reply = data['candidates'][0]['content']['parts'][0]['text']
        return {"reply": bot_reply}
    except Exception as e:
        return {"reply": "I'm having trouble connecting to my brain right now. Please try again later!"}

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        os.makedirs(app.config['PROFILE_FOLDER'], exist_ok=True)
        
        # Create default admin if not exists
        if not User.query.filter_by(username='admin').first():
            hashed_pw = bcrypt.generate_password_hash('admin123').decode('utf-8')
            admin = User(username='admin', email='admin@autism.com', password=hashed_pw, role='admin', is_approved=True)
            db.session.add(admin)
            db.session.commit()
            print("✅ Admin created: admin/admin123")
            
    app.run(debug=True)
