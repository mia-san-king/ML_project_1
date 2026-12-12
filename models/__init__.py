"""Selected geolocation models and legacy import paths for their training components."""
from pathlib import Path

# Earlier checkpoints and training scripts import helpers as models.<component>.
__path__.append(str(Path(__file__).resolve().parent.parent / "model_support"))
