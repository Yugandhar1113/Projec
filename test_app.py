#!/usr/bin/env python3
"""
Test script for the Road Traffic Accident Prediction Flask application
"""

import sys
import os

def test_imports():
    """Test if all required packages can be imported"""
    try:
        import flask
        import pandas
        import numpy
        import sklearn
        import matplotlib
        import seaborn
        import plotly
        import joblib
        print("✓ All required packages are available")
        return True
    except ImportError as e:
        print(f"✗ Missing package: {e}")
        return False

def test_data_file():
    """Test if the data file exists and is readable"""
    try:
        import pandas as pd
        df = pd.read_csv('accident_data.csv')
        print(f"✓ Data file loaded successfully with {len(df)} records")
        print(f"  Columns: {list(df.columns)}")
        print(f"  Severity distribution:\n{df['severity'].value_counts()}")
        return True
    except Exception as e:
        print(f"✗ Error loading data file: {e}")
        return False

def test_model_training():
    """Test if the model can be trained"""
    try:
        from app import AccidentPredictor
        
        predictor = AccidentPredictor()
        df = predictor.load_data('accident_data.csv')
        X, y = predictor.preprocess_data(df)
        accuracy, y_test, y_pred, feature_importance, report = predictor.train_model(X, y)
        
        print(f"✓ Model trained successfully with {accuracy:.2%} accuracy")
        print(f"  Feature importance: {list(feature_importance.keys())}")
        return True
    except Exception as e:
        print(f"✗ Error training model: {e}")
        return False

def main():
    """Run all tests"""
    print("Testing Road Traffic Accident Prediction Application")
    print("=" * 50)
    
    tests = [
        ("Package Imports", test_imports),
        ("Data File", test_data_file),
        ("Model Training", test_model_training)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        if test_func():
            passed += 1
        else:
            print(f"  Please install missing packages: pip install -r requirements.txt")
    
    print(f"\n{'=' * 50}")
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("✓ All tests passed! The application is ready to run.")
        print("\nTo start the application:")
        print("  python app.py")
        print("  Then open http://localhost:5000 in your browser")
    else:
        print("✗ Some tests failed. Please fix the issues before running the application.")

if __name__ == "__main__":
    main()
