"""Keep progress bars and messages on the same terminal stream."""

import sys

from tqdm import tqdm


def progress_bar(iterable=None, **kwargs):
    """Use live bars in a terminal and plain messages in redirected logs."""
    stream = kwargs.setdefault('file', sys.stdout)
    kwargs.setdefault('dynamic_ncols', True)
    kwargs.setdefault('disable', not stream.isatty())
    return tqdm(iterable, **kwargs)


def write(message):
    """Print a complete message above any active progress bars."""
    tqdm.write(str(message), file=sys.stdout)
