"""Configuration, on-disk layout and the write-once rule.

A configuration file names a pixel snapshot and a run under one data root::

    <dataRoot>/pixels/<pixels>/         opdb snapshot, independent of pfs_utils (stage 1)
    <dataRoot>/runs/<run>/<NN_stage>/   everything computed with one pfs_utils and instdata

A stage writes into ``<dir>.partial`` and renames it to ``<dir>`` once complete, with its
MANIFEST.yaml.  A complete directory is never written again: a stage refuses to start when its
directory exists.  A ``.partial`` directory is resumed: files already in it are kept.
"""
import datetime
import getpass
import hashlib
import os
import pathlib
import socket
import subprocess

import yaml

PACKAGE = pathlib.Path(__file__).resolve().parent.parent
"""python/ics/cobraCharmer of the checkout running the recipe: its code is recorded in manifests."""
PYTHON = PACKAGE.parent.parent
"""python/ directory of that checkout, put on PYTHONPATH."""


def loadConfig(path):
    """The configuration as a `dict`, with ``configPath`` added."""
    path = pathlib.Path(path).resolve()
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg['configPath'] = str(path)
    return cfg


def checkEnvironment(cfg):
    """Raise unless pfs_utils is imported from the configured tree and PFS_INSTDATA_DIR is the
    configured instdata (``recipe.sh`` sets both)."""
    import pfs.utils
    want = (pathlib.Path(cfg['pfsUtils']) / 'python').resolve()
    got = pathlib.Path(pfs.utils.__file__).resolve()
    if want not in got.parents:
        raise RuntimeError(f'pfs.utils imported from {got}, not from {want}')
    if pathlib.Path(os.environ.get('PFS_INSTDATA_DIR', '')).resolve() != pathlib.Path(cfg['instdata']).resolve():
        raise RuntimeError(f'PFS_INSTDATA_DIR={os.environ.get("PFS_INSTDATA_DIR")}, not {cfg["instdata"]}')


def opdbQuery(cfg):
    """``query(sql, **params)`` on the configured opdb host (read only), ``:name`` placeholders."""
    from pfs.utils.database.opdb import OpDB
    db = OpDB(host=cfg.get('opdbHost', 'pfsa-db'))

    def query(sql, **params):
        return db.query_dataframe(sql, params=params)

    return query


def pixelsDir(cfg):
    return pathlib.Path(cfg['dataRoot']) / 'pixels' / cfg['pixels']['name']


def runDir(cfg):
    return pathlib.Path(cfg['dataRoot']) / 'runs' / cfg['run']['name']


def stageDir(cfg, stage):
    """Directory of a run's stage, e.g. ``stageDir(cfg, '02_positions')``."""
    return runDir(cfg) / stage


def complete(path):
    """Whether a stage directory is complete (renamed from .partial, manifest written)."""
    path = pathlib.Path(path)
    return path.is_dir() and (path / 'MANIFEST.yaml').exists()


def resolveInput(cfg, spec):
    """A file named in the configuration: a path, or ``{stage: NN_name, file: relative path}`` in a
    complete stage of the run."""
    if isinstance(spec, dict):
        return requireComplete(stageDir(cfg, spec['stage'])) / spec['file']
    return pathlib.Path(spec)


def requireComplete(path):
    if not complete(path):
        raise RuntimeError(f'{path} is not a complete stage directory: run its stage first')
    return pathlib.Path(path)


class Stage:
    """A stage's output directory under the write-once rule.

    Parameters
    ----------
    path : `pathlib.Path`
        The complete directory the stage produces.
    """

    def __init__(self, path):
        self.final = pathlib.Path(path)
        self.partial = self.final.with_name(self.final.name + '.partial')
        self.started = datetime.datetime.now().astimezone().isoformat(timespec='seconds')

    def open(self):
        """Create (or resume) the partial directory; refuse if the stage is already complete."""
        if self.final.exists():
            raise FileExistsError(f'{self.final} exists: a complete stage is never rewritten. '
                                  f'Use a new run name to recompute it.')
        self.partial.mkdir(parents=True, exist_ok=True)
        return self.partial

    def has(self, name):
        return (self.partial / name).exists()

    def path(self, name):
        p = self.partial / name
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def writeParquet(self, name, df):
        """Write `df` to ``name`` atomically; refuse to replace an existing file."""
        p = self.path(name)
        if p.exists():
            raise FileExistsError(p)
        tmp = p.with_name(p.name + '.tmp')
        df.to_parquet(tmp, index=False, compression='zstd')
        os.replace(tmp, p)

    def writeCsv(self, name, df):
        p = self.path(name)
        if p.exists():
            raise FileExistsError(p)
        tmp = p.with_name(p.name + '.tmp')
        df.to_csv(tmp, index=False, compression='gzip' if p.suffix == '.gz' else None)
        os.replace(tmp, p)

    def finish(self, cfg, extra=None):
        """Write MANIFEST.yaml and rename the partial directory to its final name."""
        stray = list(self.partial.rglob('*.tmp'))
        if stray:
            raise RuntimeError(f'unfinished writes in {self.partial}: {stray[:3]}')
        manifest = dict(stage=self.final.name, started=self.started,
                        finished=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
                        user=getpass.getuser(), host=socket.gethostname(), config=cfg,
                        cobraCharmer=gitState(PACKAGE))
        manifest.update(extra or {})
        with open(self.partial / 'MANIFEST.yaml', 'w') as f:
            yaml.safe_dump(manifest, f, sort_keys=False)
        os.rename(self.partial, self.final)
        return self.final


def gitState(path):
    """Commit and dirtiness of the git tree holding `path` (None outside git or before a first
    commit), and the sha256 of its python files, which identifies the code in every case."""
    path = pathlib.Path(path)

    def git(*args):
        r = subprocess.run(['git', '-C', str(path), *args], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    h = hashlib.sha256()
    for f in sorted(path.rglob('*.py')):
        if '.git' not in f.parts:
            h.update(str(f.relative_to(path)).encode())
            h.update(f.read_bytes())
    state = dict(path=str(path), commit=git('rev-parse', '--verify', '-q', 'HEAD'), pythonSha256=h.hexdigest())
    if state['commit']:
        diff = git('diff', 'HEAD') or ''
        state.update(branch=git('rev-parse', '--abbrev-ref', 'HEAD'), dirty=bool(diff),
                     diffSha256=hashlib.sha256(diff.encode()).hexdigest() if diff else None)
    return state
