#!/usr/bin/env python3
"""T2 change-dependent completion: ``build_crossfile_tasks.py --mode evo``.

Targets reference a symbol added or re-signatured after the anchor commit (first
timeline commit; last train commit for in-repo val/test), and the target line itself
is new since the anchor. See ``build_crossfile_tasks.py`` for the full construction.
"""

import sys

from build_crossfile_tasks import main

if __name__ == "__main__":
    if "--mode" not in sys.argv:
        sys.argv[1:1] = ["--mode", "evo"]
    main()
