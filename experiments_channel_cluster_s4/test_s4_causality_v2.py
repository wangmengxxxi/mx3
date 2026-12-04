"""Read-only standalone entry point for the independent v2 synthetic gates."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).parent/'v2'))
from test_s4_causality_v2 import main
if __name__=='__main__':main()
