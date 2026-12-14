# Wrapper for the VS Code extension "vscode-pydata-viewer" (Percy.vscode-pydata-viewer).
# The extension only knows .pkl/.pt/.pth/.npy; our dataset files end in .ds/.tsds and
# would be treated as NumPy files. This script forces the PyTorch loader for them and
# otherwise hands over to the extension's own read_files.py unchanged.
# Usage (called by the extension): python pydata_viewer_ds.py <file_type> <file_path> [mode]
import glob      # find the installed extension folder (version number may change)
import os        # path handling
import sys       # argv / sys.path

# Locate the newest installed version of the extension and its pyscripts folder.
ext_dirs = sorted(glob.glob(os.path.expanduser("~/.vscode/extensions/percy.vscode-pydata-viewer-*")))
if not ext_dirs:
    print("<span style='color:red'>vscode-pydata-viewer extension not found</span>")
    sys.exit(0)
sys.path.insert(0, os.path.join(ext_dirs[-1], "pyscripts"))

import read_files  # the extension's original formatter / loader

# Force PyTorch loading (FileType.PYTORCH = 2) for our dataset extensions.
if len(sys.argv) > 2 and sys.argv[2].lower().endswith((".ds", ".tsds")):
    sys.argv[1] = str(read_files.FileType.PYTORCH.value)

read_files.main()
