import logging
import sys

from bbTT.monitoring.logger.log_level import COLORS, RESET


class ColoredFormatter(logging.Formatter):
    """
    Colors a formatted log line based on its level name.

    For a given log level name, look up the color in COLORS.
    Covers both, standard and custom case.
    Levels with not entry are colorless.
    """

    def __init__(self, fmt=None, datefmt=None, style="%", use_color=True, stream=None):
        super().__init__(fmt=fmt, datefmt=datefmt, style=style)
        stream = stream if stream is not None else sys.stderr
        self.use_color = use_color and hasattr(stream, "isatty") and stream.isatty()

    def format(self, record):
        # line breaks at the start of a message are moved in front of the whole log line
        # ex. "\n===== fold 0 =====" gives an empty line and then "[10:46:56] INFO ...: ===== fold 0 ====="
        # otherwise time and level would stand alone on a line and the message would follow without them
        text = record.getMessage()
        line_breaks = text[: len(text) - len(text.lstrip("\n"))]
        if line_breaks:
            # HINT: work on a copy, the same record also goes to the other handlers
            record = logging.makeLogRecord(record.__dict__)
            record.msg, record.args = text.lstrip("\n"), None

        # get the original log message
        message = super().format(record)
        if not self.use_color:
            return line_breaks + message

        color = COLORS.get(record.levelname, "")
        if not color:
            return line_breaks + message
        return f"{line_breaks}{color}{message}{RESET}"
