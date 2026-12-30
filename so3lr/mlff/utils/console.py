"""Progress lines from training and data loading that suit both the CLI and scripts."""
import logging
import sys
import time

from so3lr.cli.formatting import duration_label

_LOGGER = logging.getLogger('SO3LR')
FIRST_PROGRESS = 10     # seconds of work before the first line of say_progress,
PROGRESS_INTERVAL = 60  # and between the later ones


def say(message, level=logging.INFO, file=None):
    """Log under the CLI, whose live display owns the terminal; print for a script that set
    up no SO3LR logging, so its stdout keeps the lines it always had. Under the CLI, a
    DEBUG line (such as the parameter tree) stays out of the log file."""
    if _LOGGER.isEnabledFor(logging.INFO) and _LOGGER.hasHandlers():
        _LOGGER.log(level, message)
    else:
        print(message, file=file)


def say_progress(unit, total=None):
    """progress(done), to be called as work gets done: says how much, first after ten seconds and
    then at most once a minute (a script's on stderr)."""
    first = due = None

    def progress(done):
        nonlocal first, due
        now = time.monotonic()
        if first is None:
            # The time left is judged from here on: the first unit often includes compilation.
            first, due = (now, done), now + FIRST_PROGRESS
        if now < due:
            return
        due = now + PROGRESS_INTERVAL
        if total is None:
            say(f'Progress {done:,} {unit}', file=sys.stderr)
            return
        started, before = first
        left = (total - done) * (now - started) / (done - before) if done > before else None
        say(f'Progress {done / total:.1%} · {done:,}/{total:,} {unit}'
            + (f' · ETA {duration_label(left)}' if left else ''), file=sys.stderr)
    return progress
