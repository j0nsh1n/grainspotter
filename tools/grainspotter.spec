# Packs the window into dist/Grainspotter, a folder with Grainspotter.exe that needs no Python:
#   uv run --extra app --group pack pyinstaller tools/grainspotter.spec
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

root = Path(SPECPATH).parent
a = Analysis(
    [str(root / "src/noise_analyzer/app/__main__.py")],
    pathex=[str(root / "src")],
    datas=[*collect_data_files("noise_analyzer.app"), (str(root / "LICENSE"), ".")],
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
