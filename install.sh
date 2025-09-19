#!/bin/bash

echo "Installing Road Traffic Accident Prediction Application"
echo "====================================================="

echo "Installing Python packages..."
pip install -r requirements.txt

if [ $? -ne 0 ]; then
    echo "Error installing packages. Please check your Python installation."
    exit 1
fi

echo ""
echo "Installation completed successfully!"
echo ""
echo "To run the application:"
echo "  python app.py"
echo ""
echo "Then open http://localhost:5000 in your browser"
echo ""
