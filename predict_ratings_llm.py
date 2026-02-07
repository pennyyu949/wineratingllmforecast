"""
LLM-based wine rating prediction for wine regions across different SSP scenarios.

This script is a backward-compatible entry point that delegates to the modular structure.

Usage:
    python3 predict_ratings_llm.py --region Bordeaux --data_dir preprocessed/bordeaux
    
"""
from experiments.main import main

if __name__ == '__main__':
    main()
