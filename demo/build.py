"""Assemble the GitHub Pages demo into _site: the real dashboard, run by stlite in the browser."""
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "_site"  # a fresh checkout in CI; safe to overwrite locally
SITE.mkdir(exist_ok=True)
for name in ["app.py", "ui.py", "bnpl_ml.py", "bnpl_dataset.csv", ".streamlit", "reports"]:
    src = ROOT / name
    if src.is_dir():
        shutil.copytree(src, SITE / name, dirs_exist_ok=True)
    else:
        shutil.copy(src, SITE / name)
for name in ["index.html", "demo_model.py"]:
    shutil.copy(ROOT / "demo" / name, SITE / name)

# The pickled model cannot be loaded in the browser, so the demo fits the same model there.
app = (SITE / "app.py").read_text()
old = "    return joblib.load(MODEL_PATH)\n"
assert app.count(old) == 1, "load_model changed: update demo/build.py"
(SITE / "app.py").write_text(app.replace(old, "    import demo_model\n    return demo_model.load()\n"))

# Every file the page asks stlite to mount must exist.
missing = [u for u in re.findall(r'"url": "\./([^"]+)"', (SITE / "index.html").read_text()) if not (SITE / u).is_file()]
assert not missing, f"missing from site: {missing}"
(SITE / ".nojekyll").touch()
