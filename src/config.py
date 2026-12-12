"""Config loading: defaults from configs/default.py, then a YAML file, then command-line overrides."""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from configs.default import get_cfg_defaults  # noqa: E402


def load_config(config_file=None, opts=None):
    cfg = get_cfg_defaults()
    if config_file:
        cfg.merge_from_file(config_file)
    if opts:
        cfg.merge_from_list(list(opts))
    cfg.freeze()
    return cfg
