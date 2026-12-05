import argparse
import logging
import sys

from .config import load_config
from .runtime import run_monitor


def main(argv=None):
    parser = argparse.ArgumentParser(description="Deterministic MRNA top-signal monitor")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", choices=("auto", "intraday", "close"), default="auto")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        config = load_config(args.config)
        result = run_monitor(config, args.mode)
        logging.getLogger(__name__).info("Monitor result: %s", result)
        return 0
    except Exception:
        logging.getLogger(__name__).exception("MRNA monitor failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
