"""
Inference - Wrapper Script
Ensures proper import paths
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Now run the inference module
from src import inference

if __name__ == "__main__":
    inference.main()
