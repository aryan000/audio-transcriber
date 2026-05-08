#!/bin/bash
set -e

echo "=== Audio Transcriber Setup ==="
echo ""

# Check ffmpeg
if ! command -v ffmpeg &>/dev/null; then
    if command -v brew &>/dev/null; then
        echo "Installing ffmpeg..."
        brew install ffmpeg
    else
        echo "ERROR: ffmpeg not found. Install Homebrew first: https://brew.sh"
        exit 1
    fi
else
    echo "✓ ffmpeg found"
fi

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

source venv/bin/activate

echo "Installing Python dependencies..."
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet

echo ""
echo "=== Setup complete! ==="
echo ""
echo "To run the app:"
echo "  cd $(pwd)"
echo "  source venv/bin/activate"
echo "  python app.py"
echo ""
echo "Then open http://localhost:7860 in your browser."
echo ""
echo "Before first use:"
echo "  1. Accept model terms at https://huggingface.co/pyannote/speaker-diarization-3.1"
echo "  2. Accept model terms at https://huggingface.co/pyannote/segmentation-3.0"
echo "  3. Get your token at https://huggingface.co/settings/tokens"
