# Road Traffic Accident Prediction using ML Models

A Flask web application that predicts road traffic accident severity using machine learning models. The application uses Random Forest classifier to predict accident severity based on various factors like weather conditions, road type, driver characteristics, and more.

## Features

- **Machine Learning Prediction**: Uses Random Forest classifier to predict accident severity
- **Interactive Web Interface**: User-friendly form for inputting accident parameters
- **Data Visualization**: Interactive charts showing accident patterns and distributions
- **Real-time Predictions**: Get instant predictions with probability scores
- **Model Training**: Train the model with sample data or your own dataset
- **Authentication**: Login/Registration with protected training/visualization routes

## Installation

1. Clone or download this project
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Run the Flask application:
   ```bash
   python app.py
   ```

2. Open your web browser and navigate to `http://localhost:5000`

3. Register or Login to access protected features:
   - Visit `/register` to create an account (username + password)
   - Visit `/login` to sign in
   - Once signed in, you can use:
     - `POST /train` (via Train Model button)
     - `GET /visualize` (Data Charts)
     - `GET /model_info` (Model Info)

4. Click "Train Model" to train the machine learning model with sample data

5. Fill in the prediction form with accident details and click Predict

6. View data visualizations or model info from the right panel

## Model Features

The model uses the following features for prediction:

- **Age**: Driver's age (18-80)
- **Gender**: Male/Female
- **Weather**: Clear, Rain, Snow, Fog
- **Road Type**: Highway, City, Rural
- **Time of Day**: Morning, Afternoon, Evening, Night
- **Day of Week**: Monday through Sunday
- **Speed Limit**: 30-80 mph
- **Vehicle Type**: Car, Truck, Motorcycle, Bus
- **Alcohol Involved**: Yes/No
- **Distraction**: Yes/No
- **Previous Accidents**: Number of previous accidents (0-10)

## Prediction Output

The model predicts accident severity in four categories:
- **Minor**: Low severity accidents
- **Moderate**: Medium severity accidents
- **Severe**: High severity accidents
- **Fatal**: Fatal accidents

## File Structure

```
Project 1/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── accident_data.csv     # Sample accident dataset
├── templates/
│   ├── index.html        # Web interface template
│   ├── login.html        # Login page
│   └── register.html     # Registration page
├── test_app.py          # Test script
├── install.bat          # Windows installer
├── install.sh           # Linux/Mac installer
└── README.md            # Documentation
```

## API Endpoints

- `GET /`: Main web interface
- `GET /login`: Login page
- `GET /register`: Registration page
- `POST /train`: Train the machine learning model (login required)
- `POST /predict`: Get accident severity prediction
- `GET /visualize`: Get data visualizations (login required)
- `GET /model_info`: Get model feature importance (login required)

## Customization

To use your own dataset:

1. Replace `accident_data.csv` with your data
2. Ensure your CSV has the same column structure
3. Update the feature columns in `app.py` if needed
4. Retrain the model using the web interface

## Dependencies

- Flask 2.3.3
- Flask-Login 0.6.3
- Flask-Bcrypt 1.0.1
- pandas 2.0.3
- numpy 1.24.3
- scikit-learn 1.3.0
- matplotlib 3.7.2
- seaborn 0.12.2
- plotly 5.15.0
- joblib 1.3.2

## Notes

- This app runs with Flask’s development server. For production, use a WSGI server and set a strong `app.secret_key`.
- The example uses SQLite for users (`users.db`). Backup or migrate to a managed DB for production.

## License

This project is open source and available under the MIT License.
