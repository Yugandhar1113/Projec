from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from flask_bcrypt import Bcrypt
import sqlite3
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objs as go
import plotly.express as px
from plotly.utils import PlotlyJSONEncoder
import json

app = Flask(__name__)
app.secret_key = 'change-this-in-production'

# Auth setup
login_manager = LoginManager()
login_manager.login_view = 'login'
login_manager.init_app(app)

bcrypt = Bcrypt(app)

DB_PATH = 'users.db'

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE,
            password_hash TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()

init_db()

class User(UserMixin):
    def __init__(self, user_id, username, email, password_hash):
        self.id = str(user_id)
        self.username = username
        self.email = email
        self.password_hash = password_hash

    @staticmethod
    def get_by_id(user_id):
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT id, username, email, password_hash FROM users WHERE id=?", (user_id,))
        row = cur.fetchone()
        conn.close()
        if row:
            return User(*row)
        return None

    @staticmethod
    def get_by_username(username):
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT id, username, email, password_hash FROM users WHERE username=?", (username,))
        row = cur.fetchone()
        conn.close()
        if row:
            return User(*row)
        return None

    @staticmethod
    def create(username, email, password):
        password_hash = bcrypt.generate_password_hash(password).decode('utf-8')
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
            (username, email, password_hash),
        )
        conn.commit()
        user_id = cur.lastrowid
        conn.close()
        return User(user_id, username, email, password_hash)

    def check_password(self, password):
        return bcrypt.check_password_hash(self.password_hash, password)


@login_manager.user_loader
def load_user(user_id):
    return User.get_by_id(user_id)

class AccidentPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = []
        
    def load_data(self, data_path):
        """Load and preprocess the accident data"""
        try:
            df = pd.read_csv(data_path)
            return df
        except FileNotFoundError:
            # Generate sample data if file doesn't exist
            return self.generate_sample_data()
    
    def generate_sample_data(self):
        """Generate sample accident data for demonstration"""
        np.random.seed(42)
        n_samples = 1000
        
        data = {
            'age': np.random.randint(18, 80, n_samples),
            'gender': np.random.choice(['Male', 'Female'], n_samples),
            'weather': np.random.choice(['Clear', 'Rain', 'Snow', 'Fog'], n_samples),
            'road_type': np.random.choice(['Highway', 'City', 'Rural'], n_samples),
            'time_of_day': np.random.choice(['Morning', 'Afternoon', 'Evening', 'Night'], n_samples),
            'day_of_week': np.random.choice(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'], n_samples),
            'speed_limit': np.random.randint(30, 80, n_samples),
            'vehicle_type': np.random.choice(['Car', 'Truck', 'Motorcycle', 'Bus'], n_samples),
            'alcohol_involved': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
            'distraction': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
            'previous_accidents': np.random.randint(0, 5, n_samples),
            'severity': np.random.choice(['Minor', 'Moderate', 'Severe', 'Fatal'], n_samples, p=[0.4, 0.3, 0.2, 0.1])
        }
        
        return pd.DataFrame(data)
    
    def preprocess_data(self, df):
        """Preprocess the data for training"""
        # Handle categorical variables
        categorical_columns = ['gender', 'weather', 'road_type', 'time_of_day', 'day_of_week', 'vehicle_type']
        
        for col in categorical_columns:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                self.label_encoders[col] = le
        
        # Select features for prediction
        feature_columns = ['age', 'gender', 'weather', 'road_type', 'time_of_day', 
                          'day_of_week', 'speed_limit', 'vehicle_type', 'alcohol_involved', 
                          'distraction', 'previous_accidents']
        
        self.feature_columns = [col for col in feature_columns if col in df.columns]
        
        X = df[self.feature_columns]
        y = df['severity']
        
        # Encode target variable
        le_target = LabelEncoder()
        y_encoded = le_target.fit_transform(y)
        self.label_encoders['severity'] = le_target
        
        return X, y_encoded
    
    def train_model(self, X, y):
        """Train the machine learning model"""
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
            
        # Train Random Forest model
        self.model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate model
        y_pred = self.model.predict(X_test_scaled)
        accuracy = self.model.score(X_test_scaled, y_test)
        
        # Get feature importance
        feature_importance = dict(zip(self.feature_columns, self.model.feature_importances_))
        
        # Get classification report
        report = classification_report(y_test, y_pred, output_dict=True)
        
        return accuracy, y_test, y_pred, feature_importance, report
    
    def predict(self, input_data):
        """Make prediction on new data"""
        if self.model is None:
            return "Model not trained yet"
        
        # Convert input to DataFrame
        df_input = pd.DataFrame([input_data])
        
        # Encode categorical variables
        for col in self.label_encoders:
            if col in df_input.columns and col != 'severity':
                df_input[col] = self.label_encoders[col].transform(df_input[col])
        
        # Select and scale features
        X = df_input[self.feature_columns]
        X_scaled = self.scaler.transform(X)
        
        # Make prediction
        prediction = self.model.predict(X_scaled)[0]
        probability = self.model.predict_proba(X_scaled)[0]
        
        # Convert prediction back to original label
        severity_prediction = self.label_encoders['severity'].inverse_transform([prediction])[0]
        
        # Get class probabilities
        classes = self.label_encoders['severity'].classes_
        probabilities = dict(zip(classes, probability))
        
        return severity_prediction, probabilities

# Initialize the predictor
predictor = AccidentPredictor()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        confirm = request.form.get('confirm', '')

        if not username or not password:
            flash('Username and password are required.', 'danger')
            return redirect(url_for('register'))
        if password != confirm:
            flash('Passwords do not match.', 'danger')
            return redirect(url_for('register'))
        if User.get_by_username(username):
            flash('Username already exists.', 'warning')
            return redirect(url_for('register'))

        user = User.create(username, email, password)
        login_user(user)
        flash('Registration successful. You are now logged in.', 'success')
        return redirect(url_for('index'))

    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')

        user = User.get_by_username(username)
        if user and user.check_password(password):
            login_user(user)
            flash('Logged in successfully.', 'success')
            next_url = request.args.get('next') or url_for('index')
            return redirect(next_url)

        flash('Invalid username or password.', 'danger')
        return redirect(url_for('login'))

    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/train', methods=['POST'])
@login_required
def train_model():
    """Train the model with sample data"""
    try:
        # Load and preprocess data
        df = predictor.load_data('accident_data.csv')
        X, y = predictor.preprocess_data(df)
        
        # Train model
        accuracy, y_test, y_pred, feature_importance, report = predictor.train_model(X, y)
        
        # Save model
        joblib.dump(predictor, 'accident_predictor.pkl')
        
        return jsonify({
            'status': 'success',
            'accuracy': accuracy,
            'feature_importance': feature_importance,
            'classification_report': report,
            'message': f'Model trained successfully with {accuracy:.2%} accuracy'
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        })

@app.route('/predict', methods=['POST'])
def predict():
    """Make accident severity prediction"""
    try:
        data = request.json
        
        # Validate input data
        required_fields = ['age', 'gender', 'weather', 'road_type', 'time_of_day', 
                          'day_of_week', 'speed_limit', 'vehicle_type', 'alcohol_involved', 
                          'distraction', 'previous_accidents']
        
        for field in required_fields:
            if field not in data:
                return jsonify({
                    'status': 'error',
                    'message': f'Missing required field: {field}'
                })
        
        # Make prediction
        prediction, probabilities = predictor.predict(data)
        
        return jsonify({
            'status': 'success',
            'prediction': prediction,
            'probabilities': probabilities
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        })

@app.route('/visualize')
@login_required
def visualize():
    """Generate data visualizations"""
    try:
        df = predictor.load_data('accident_data.csv')
        
        # Create visualizations
        fig1 = px.histogram(df, x='severity', title='Accident Severity Distribution', 
                           color_discrete_sequence=['#28a745', '#ffc107', '#fd7e14', '#dc3545'])
        fig2 = px.box(df, x='severity', y='age', title='Age Distribution by Severity',
                     color_discrete_sequence=['#28a745', '#ffc107', '#fd7e14', '#dc3545'])
        fig3 = px.bar(df.groupby('weather')['severity'].value_counts().reset_index(), 
                     x='weather', y='count', color='severity', 
                     title='Accidents by Weather Condition',
                     color_discrete_sequence=['#28a745', '#ffc107', '#fd7e14', '#dc3545'])
        
        # Add more visualizations
        fig4 = px.scatter(df, x='speed_limit', y='age', color='severity', 
                         title='Speed Limit vs Age by Severity',
                         color_discrete_sequence=['#28a745', '#ffc107', '#fd7e14', '#dc3545'])
        fig5 = px.pie(df, names='vehicle_type', title='Accidents by Vehicle Type')
        fig6 = px.bar(df.groupby('time_of_day')['severity'].value_counts().reset_index(),
                     x='time_of_day', y='count', color='severity',
                     title='Accidents by Time of Day',
                     color_discrete_sequence=['#28a745', '#ffc107', '#fd7e14', '#dc3545'])
        
        # Convert to JSON
        graphs = [
            json.dumps(fig1, cls=PlotlyJSONEncoder),
            json.dumps(fig2, cls=PlotlyJSONEncoder),
            json.dumps(fig3, cls=PlotlyJSONEncoder),
            json.dumps(fig4, cls=PlotlyJSONEncoder),
            json.dumps(fig5, cls=PlotlyJSONEncoder),
            json.dumps(fig6, cls=PlotlyJSONEncoder)
        ]
        
        return jsonify({
            'status': 'success',
            'graphs': graphs
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        })

@app.route('/model_info')
@login_required
def model_info():
    """Get model information and feature importance"""
    try:
        if predictor.model is None:
            return jsonify({
                'status': 'error',
                'message': 'Model not trained yet'
            })
        
        # Get feature importance
        feature_importance = dict(zip(predictor.feature_columns, predictor.model.feature_importances_))
        
        # Create feature importance visualization
        fig = px.bar(x=list(feature_importance.keys()), 
                    y=list(feature_importance.values()),
                    title='Feature Importance',
                    labels={'x': 'Features', 'y': 'Importance'})
        
        return jsonify({
            'status': 'success',
            'feature_importance': feature_importance,
            'feature_importance_chart': json.dumps(fig, cls=PlotlyJSONEncoder)
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True)
