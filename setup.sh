#!/bin/bash
# -----------------------------------------------------------------------------
# Setup script for Video Object Masking (Rotoscoping) Toolkit
# Optimized for Apple Silicon Macs (macOS)
# -----------------------------------------------------------------------------

set -e

# ANSI Color Codes
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BLUE}================================================================${NC}"
echo -e "${BLUE}      Video Object Masking Toolkit - Installation Script        ${NC}"
echo -e "${BLUE}================================================================${NC}"

# Check for Python 3
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Error: python3 is not installed. Please install Python 3.12 or newer.${NC}"
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo -e "Detected Python version: ${GREEN}${PYTHON_VERSION}${NC}"

# 1. Create and Activate Virtual Environment
echo -e "\n${YELLOW}[1/4] Creating Python Virtual Environment (venv)...${NC}"
if [ -d "venv" ]; then
    echo "Virtual environment already exists, skipping creation."
else
    python3 -m venv venv
    echo -e "${GREEN}Virtual environment created successfully.${NC}"
fi

# Activate venv
source venv/bin/activate

# 2. Install Python Dependencies
echo -e "\n${YELLOW}[2/4] Installing dependencies from requirements.txt...${NC}"
pip install --upgrade pip
pip install -r requirements.txt

echo -e "\n${YELLOW}[3/4] Installing vendored SAM 2 in editable mode...${NC}"
if [ -d "sam2" ]; then
    pip install -e ./sam2
    echo -e "${GREEN}SAM 2 installed successfully.${NC}"
else
    echo -e "${RED}Error: Vendored 'sam2' directory not found!${NC}"
    exit 1
fi

# 3. Compile macOS Input Switcher (Swift)
echo -e "\n${YELLOW}[4/4] Setting up macOS Input Method Switcher...${NC}"
if command -v swiftc &> /dev/null; then
    if [ -f "scripts/select_english_input.swift" ]; then
        echo "Compiling scripts/select_english_input.swift..."
        swiftc scripts/select_english_input.swift -o scripts/select_english_input
        chmod +x scripts/select_english_input
        echo -e "${GREEN}Input switcher compiled successfully.${NC}"
    else
        echo "Warning: scripts/select_english_input.swift not found."
    fi
else
    echo "Warning: 'swiftc' (Swift compiler) not found. OpenCV keyboard listener might behave unexpectedly under non-ASCII input methods."
fi

# 4. Create Runtime Folders
echo -e "\nCreating necessary runtime folders..."
mkdir -p original models masked temp_frames
echo -e "${GREEN}Folders 'original/', 'models/', 'masked/', and 'temp_frames/' initialized.${NC}"

echo -e "\n${BLUE}================================================================${NC}"
echo -e "${GREEN}                    Installation Successful!                    ${NC}"
echo -e "${BLUE}================================================================${NC}"
echo -e "To start the interactive GUI:"
echo -e "  1. Copy your input videos into the ${YELLOW}original/${NC} folder."
echo -e "  2. Run the application:"
echo -e "     ${GREEN}./venv/bin/python scripts/sam2_magic_mask.py${NC}"
echo -e ""
echo -e "To export CoreML model for GPU acceleration (Recommended):"
echo -e "     ${GREEN}./venv/bin/python scripts/export_coreml.py --eval${NC}"
echo -e "================================================================\n"
