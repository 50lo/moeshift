"""Server address helpers."""

from .config import load_cfg


def address(path=None, loader=load_cfg):
    settings = loader(path)
    return f"http://{settings['host']}:{settings['port']}"
