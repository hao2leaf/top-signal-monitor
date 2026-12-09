import argparse
import logging
import sys

from .config import load_config
from .runtime import run_monitor
from .notifier import NotificationDispatcher


def main(argv=None):
    parser = argparse.ArgumentParser(description="Deterministic MRNA top-signal monitor")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", choices=("auto", "intraday", "close", "health"), default="auto")
    parser.add_argument("--test-notify", action="store_true", help="Test configured channels without accessing state")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        config = load_config(args.config)
        if args.test_notify:
            sent = NotificationDispatcher(config).send("MRNA 渠道测试", "这是一条测试消息。未验证，仅观察。", require_all=True)
            return 0 if sent else 1
        result = run_monitor(config, args.mode)
        logging.getLogger(__name__).info("Monitor result: %s", result)
        return 0
    except Exception:
        logging.getLogger(__name__).exception("MRNA monitor failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
