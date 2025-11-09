#!/bin/bash

# Quick Start Script for DreamGym
# This script sets up the environment and runs a demo

echo "=========================================="
echo "DreamGym Quick Start"
echo "=========================================="
echo ""

# Check Python version
echo "1. Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "   Found Python $python_version"

# Create virtual environment
echo ""
echo "2. Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "   ✓ Virtual environment created"
else
    echo "   ✓ Virtual environment already exists"
fi

# Activate virtual environment
echo ""
echo "3. Activating virtual environment..."
source venv/bin/activate
echo "   ✓ Virtual environment activated"

# Install dependencies
echo ""
echo "4. Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo "   ✓ Dependencies installed"

# Install package in development mode
echo ""
echo "5. Installing DreamGym package..."
pip install -q -e .
echo "   ✓ Package installed"

# Create necessary directories
echo ""
echo "6. Creating data directories..."
mkdir -p data/{offline,experiences,checkpoints} logs results
echo "   ✓ Directories created"

# Run demo
echo ""
echo "7. Running demo..."
echo ""
echo "=========================================="
python demo.py

# Provide next steps
echo ""
echo "=========================================="
echo "Next Steps:"
echo "=========================================="
echo ""
echo "1. Run full training:"
echo "   python -m dreamgym.training.train"
echo ""
echo "2. With custom settings:"
echo "   python -m dreamgym.training.train --num-iterations 50 --batch-size 32"
echo ""
echo "3. Customize configuration:"
echo "   Edit configs/default.yaml"
echo ""
echo "4. Run tests:"
echo "   pytest tests/"
echo ""
echo "5. View documentation:"
echo "   cat README.md"
echo ""
echo "=========================================="
