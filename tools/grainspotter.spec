# Packs the window into dist/Grainspotter, a folder with Grainspotter.exe that needs no Python:
#   uv run --extra app --group pack pyinstaller tools/grainspotter.spec
import shutil
import sys
from importlib.metadata import distribution
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

root = Path(SPECPATH).parent
a = Analysis(
    [str(root / "src/noise_analyzer/app/__main__.py")],
    pathex=[str(root / "src")],
    datas=collect_data_files("noise_analyzer.app"),
    # The worker imports it only once it runs.
    hiddenimports=["noise_analyzer.app.job"],
)
exe = EXE(
    PYZ(a.pure),
    a.scripts,
    exclude_binaries=True,
    name="Grainspotter",
    console=False,
    icon=str(root / "assets/icon.ico"),
)
COLLECT(exe, a.binaries, a.datas, name="Grainspotter")

# The folder is given to other people, so the license texts of all it contains go with it.
PACKED = (
    "numpy pillow pywebview pythonnet clr_loader cffi pycparser bottle typing_extensions packaging "
    "setuptools"
).split()
texts = [("Python", Path(sys.base_prefix) / "LICENSE.txt")]
for name in PACKED:
    found = [f for f in distribution(name).files if f.name.startswith(("LICENSE", "COPYING"))]
    if not found:
        raise SystemExit(f"no license text found for {name}")
    texts += [(f"{name}: {f}", f.locate()) for f in found]
texts += [(path.stem, path) for path in sorted((root / "tools/licenses").glob("*.txt"))]
folder = Path(DISTPATH) / "Grainspotter"
with open(folder / "THIRD-PARTY-LICENSES.txt", "w", encoding="utf-8") as out:
    for title, path in texts:
        out.write(f"{'=' * 80}\n{title}\n{'=' * 80}\n\n{Path(path).read_text('utf-8')}\n\n")
shutil.copy(root / "LICENSE", folder)
