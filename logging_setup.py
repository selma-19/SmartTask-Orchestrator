import logging
import os


def configure_logging():
    """Configure root logger once with sensible defaults.
    Level can be controlled via LOG_LEVEL env (e.g., DEBUG, INFO).
    """
    root = logging.getLogger()
    if root.handlers:
        # Already configured
        return

    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)

    root.setLevel(level)
    root.addHandler(handler)
import logging
import os


def configure_logging(level: str | int | None = None) -> None:
    """Configure root logger for the app with a consistent, readable format.

    Set LOG_LEVEL env var to override (default INFO). Avoid duplicate handlers
    if configure_logging is called multiple times.
    """
    if level is None:
        level = os.getenv("LOG_LEVEL", "INFO")

    root = logging.getLogger()
    if root.handlers:
        # Already configured; just adjust level
        root.setLevel(level)
        return

    fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    datefmt = "%H:%M:%S"
    logging.basicConfig(level=level, format=fmt, datefmt=datefmt)

    # Quiet overly chatty libs unless explicitly requested
    for noisy in ("httpx", "urllib3", "openai", "crewai", "langchain"):
        logging.getLogger(noisy).setLevel(os.getenv("NOISY_LIB_LEVEL", "WARNING"))
