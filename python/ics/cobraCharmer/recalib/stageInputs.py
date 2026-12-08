"""Inputs of a stage: the upstream stage by default, or what the configuration names instead.

A section's ``inputs`` map overrides an input by name with a path or ``{stage: NN_name, file: f}``
(`layout.resolveInput`), e.g. to run a stage on files that were not produced by this recipe.
"""

from ics.cobraCharmer.recalib import layout


def resolve(cfg, section, name, default):
    """Path of input `name` of a configuration section: ``cfg[section]['inputs'][name]`` if given, else
    `default` (a path or a stage spec)."""
    return layout.resolveInput(cfg, cfg[section].get('inputs', {}).get(name, default))


def positions(cfg, section):
    """Stage 2 directory (``inputs.positions`` overrides it)."""
    return resolve(cfg, section, 'positions', {'stage': '02_positions', 'file': '.'})


def pixels(cfg, section):
    """Stage 1 snapshot directory (``inputs.pixels`` overrides it)."""
    spec = cfg[section].get('inputs', {}).get('pixels')
    return (
        layout.resolveInput(cfg, spec) if spec is not None else layout.requireComplete(layout.pixelsDir(cfg))
    )
