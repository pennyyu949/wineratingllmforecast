"""
Wine & climate research codebase — shared package root.

Subpackages
-----------
winemag
    WineMag 130k ETL, catalog, maps (dashboard + batch scripts).
"""

from wineclimate.paths import project_root

__all__ = ["project_root"]
