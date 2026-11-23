import sys, os
sys.path.insert(0, r"C:\Users\sebas\Dev\medai-paperlens")
import app.evaluation.generation as g
if os.environ.get("THINK") == "1":
    g.ollama_think_for = lambda model: True  # scratch only: thinking ON
from scripts.eval_generation import main
sys.exit(main(sys.argv[1:]))
