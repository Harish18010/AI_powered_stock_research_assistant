import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_docs = Path(tempfile.mkdtemp())
shutil.copytree(ROOT / "sample_docs" / "DEMO", _docs / "DEMO")

os.environ["DEMO_MODE"] = "1"
os.environ.pop("GEMINI_API_KEY", None)
os.environ["DOCS_DIR"] = str(_docs)
os.environ.pop("API_KEY", None)
