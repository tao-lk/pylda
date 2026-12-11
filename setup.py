"""Shim so that ``pip install .`` and ``python -m build`` pick up the pylda build.

All metadata and the two Cython extension definitions live in setup_pylda.py;
this file only forwards to it. Keeping one definition avoids the two entry
points drifting apart.
"""

import os
import runpy

_here = os.path.dirname(os.path.abspath(__file__))
runpy.run_path(os.path.join(_here, "setup_pylda.py"), run_name="__main__")
