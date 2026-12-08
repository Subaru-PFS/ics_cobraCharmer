"""Shell exports for a configuration: ``eval "$(python -m ics.cobraCharmer.recalib.env config.yaml)"``.

PFS_INSTDATA_DIR is the configured instdata; PYTHONPATH gets the configured pfs_utils, then the
python/ directory of this cobraCharmer checkout, then whatever the stack set.
"""
import os
import shlex
import sys

from ics.cobraCharmer.recalib import layout

cfg = layout.loadConfig(sys.argv[1])
paths = [os.path.join(cfg['pfsUtils'], 'python'), str(layout.PYTHON)]
print(f'export PFS_INSTDATA_DIR={shlex.quote(cfg["instdata"])}')
print(f'export PYTHONPATH={shlex.quote(":".join(paths))}:"$PYTHONPATH"')
