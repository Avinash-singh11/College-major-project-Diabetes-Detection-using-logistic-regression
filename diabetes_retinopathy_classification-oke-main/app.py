import os
import time
import uuid

import firebase_admin
import numpy as np
import tensorflow as tf
from firebase_admin import auth, credentials, firestore
from flask import (Flask, flash, redirect, render_template, request, session,
                   url_for)

app = Flask(__name__)
app.secret_key = os.urandom(24)
UPLOAD_FOLDER = 'static/uploads/'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Firebase Admin SDK initialization
cred = credentials.Certificate("my-untitled-project-a490d-firebase-adminsdk-h9oop-fa2bb33f60.json")
firebase_admin.initialize_app(cred)
db = firestore.client()

# Load TFLite model and allocate tensors
interpreter = tf.lite.Interpreter(model_path='model/model.tflite')
interpreter.allocate_tensors()

# Function to perform inference
def predict(input_data):
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Preprocess the input data if necessary
    input_data = np.array(input_data, dtype=np.float32)

    # Set the tensor to point to the input data to be inferred
    interpreter.set_tensor(input_details[0]['index'], input_data)

    # Run inference
    interpreter.invoke()

    # Get the output data
    output_data = interpreter.get_tensor(output_details[0]['index'])
    return output_data

# Create a dummy session for development purposes
def init_session():
    # Only set a user session if one doesn't exist
    if 'user' not in session:
        session['user'] = {
            'uid': f"user_{uuid.uuid4().hex[:8]}",
            'username': 'Avinash'  # Default username
        }
    return session['user']

@app.route('/')
def home():
    # Initialize session
    init_session()
    return redirect(url_for('index'))

@app.route('/index')
def index():
    # Initialize session
    user = init_session()
    return render_template('index.html', user=user['username'])

@app.route('/analysis')
def analysis():
    # Initialize session
    user = init_session()
    return render_template('analysis.html', user=user['username'])

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    # Initialize session
    user = init_session()
    
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part', 'danger')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('No selected file', 'danger')
            return redirect(request.url)
        if file:
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(file_path)

            # Image processing and prediction logic here
            image = tf.keras.preprocessing.image.load_img(file_path, target_size=(224, 224))
            input_data = tf.keras.preprocessing.image.img_to_array(image)

            # Flip the image horizontally
            input_data = tf.image.flip_left_right(input_data)

            # Expand dimensions to fit model input
            input_data = np.expand_dims(input_data, axis=0)

            # Perform prediction
            prediction = predict(input_data)

            # Convert prediction to readable format if necessary
            prediction_class = np.argmax(prediction, axis=1)
            class_labels = ['Normal', 'Non Proliferative Diabetic Retinopathy', 'Proliferative Diabetic Retinopathy']
            predicted_label = class_labels[prediction_class[0]]
            
            # Ensure confidence is between 0-100%
            confidence = float(prediction[0][prediction_class[0]])
            # Convert to percentage (0-100 scale)
            confidence = min(confidence * 100, 100)  # Cap at 100%

            return render_template('upload.html', 
                                  user=user['username'], 
                                  img_path=file_path, 
                                  result=predicted_label, 
                                  confidence=confidence)
    return render_template('upload.html', user=user['username'])
# Add this new route to your Flask application

@app.route('/model_accuracy', methods=['GET', 'POST'])
def model_accuracy():
    # Initialize session
    user = init_session()
    
    accuracy_result = None
    report = None
    confusion_matrix_path = None
    
    if request.method == 'POST':
        test_data_dir = request.form.get('test_data_dir')
        
        if os.path.isdir(test_data_dir):
            try:
                # Calculate accuracy
                from accuracy_calculator import calculate_model_accuracy
                
                accuracy, report, _ = calculate_model_accuracy(
                    test_data_dir=test_data_dir,
                    model_path='model/model.tflite',
                    img_size=(224, 224)
                )
                
                accuracy_result = round(accuracy * 100, 2)
                confusion_matrix_path = url_for('static', filename='confusion_matrix.png')
                
                flash(f'Model evaluation completed successfully! Accuracy: {accuracy_result}%', 'success')
            except Exception as e:
                flash(f'Error calculating model accuracy: {str(e)}', 'danger')
        else:
            flash('Invalid test data directory', 'danger')
    
    return render_template(
        'model_accuracy.html',
        user=user['username'],
        accuracy=accuracy_result,
        report=report,
        confusion_matrix_path=confusion_matrix_path
    )

@app.route('/send_user')
def send_user():
    # Initialize session
    user = init_session()
    return render_template('send_user.html', user=user['username'])

@app.route('/faq')
def faq():
    # Initialize session
    user = init_session()
    return render_template('faq.html', user=user['username'])

@app.route('/chat')
def chat():
    # Initialize session
    user = init_session()
    
    # Get the other user ID from the request parameters
    other_user_id = request.args.get('other_user_id', 'support')  # Default to 'support' if not specified
    
    # Generate chat ID
    chat_id = f"{user['uid']}_{other_user_id or 'general'}"
    
    return render_template('chat.html', 
                          user=user['username'], 
                          other_user_id=other_user_id, 
                          user_id=user['uid'], 
                          chat_id=chat_id)

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('index'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        # For development purposes, just create a session
        session['user'] = {
            'uid': f"user_{uuid.uuid4().hex[:8]}",
            'username': 'Avinash',
            'email': email
        }
        flash('Login successful!', 'success')
        return redirect(url_for('index'))
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        username = request.form.get('username', 'New User')
        
        # For development purposes, just create a session
        session['user'] = {
            'uid': f"user_{uuid.uuid4().hex[:8]}",
            'username': username,
            'email': email
        }
        flash('Registration successful!', 'success')
        return redirect(url_for('index'))
    return render_template('register.html')

@app.route('/send_recommendation', methods=['GET', 'POST'])
def send_recommendation():
    # Initialize session
    user = init_session()
    
    if request.method == 'POST':
        target_user = request.form.get('user')
        recommendation = request.form.get('recommendation')
        warning = request.form.get('warning')
        date = request.form.get('date')
        image = request.files.get('image')

        image_url = ''
        if image and image.filename:
            # Create directory if it doesn't exist
            recommendation_dir = os.path.join(app.config['UPLOAD_FOLDER'], 'recommendation_images')
            os.makedirs(recommendation_dir, exist_ok=True)
            
            # Save image
            image_filename = f"{int(time.time())}_{image.filename}"
            image_path = os.path.join(recommendation_dir, image_filename)
            image.save(image_path)
            
            # Generate URL
            image_url = url_for('static', filename=f'uploads/recommendation_images/{image_filename}', _external=True)

        # Save to Firestore
        db.collection('recommendations').add({
            'uid': target_user,
            'recommendation': recommendation,
            'date': date,
            'imageUrl': image_url,
            'createdAt': firestore.SERVER_TIMESTAMP
        })

        if warning:
            db.collection('warnings').add({
                'uid': target_user,
                'warning': warning,
                'createdAt': firestore.SERVER_TIMESTAMP
            })

        flash('Data sent successfully!', 'success')
        return redirect(url_for('send_recommendation'))
    
    return render_template('advice.html', user=user['username'])

if __name__ == '__main__':
    app.run(debug=True, port=5001)