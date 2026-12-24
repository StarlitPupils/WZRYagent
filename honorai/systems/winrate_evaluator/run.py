"""Run from source without installing the parent game-control project."""
from pathlib import Path
import sys
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from winrate_eval.cli import main

if __name__=='__main__':main()
