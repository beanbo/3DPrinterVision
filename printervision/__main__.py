"""3DPrinterVision command line interface."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .pipeline import Analyzer, load_frame
from .review import evaluate
from .runner import collect, replay


def _positive(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive finite number")
    return number


def _analysis_options(parser):
    parser.add_argument("--calibration", type=Path, help="Directory with verified empty-bed references")
    parser.add_argument("--max-gap-seconds", type=_positive, default=100,
                        help="Maximum gap for a temporal comparison (default: 100)")
    parser.add_argument("--detachment-lookback-seconds", type=_positive,
                        help="Look back over up to four continuous samples for a similar pose (default: max gap)")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m printervision", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    camera = sub.add_parser("collect", help="Capture from a CC2 camera and analyze locally")
    camera.add_argument("output", type=Path)
    camera.add_argument("--host", required=True, help="Printer LAN address or DNS name")
    camera.add_argument("--hours", type=_positive, default=24)
    camera.add_argument("--interval-seconds", type=int, default=60)
    _analysis_options(camera)

    for name, help_text in (("replay", "Analyze captured frames offline"),
                            ("watch", "Follow an existing capture run without opening a camera connection")):
        replay_parser = sub.add_parser(name, help=help_text)
        replay_parser.add_argument("source", type=Path)
        replay_parser.add_argument("output", type=Path)
        _analysis_options(replay_parser)
        if name == "watch":
            replay_parser.add_argument("--poll-seconds", type=_positive, default=5)

    review = sub.add_parser("evaluate", help="Compare detections with reviewed labels")
    review.add_argument("run", type=Path)
    review.add_argument("labels", type=Path)
    photo = sub.add_parser("review-photo", help="Review an original completion photo for visible parts and tangled filament")
    photo.add_argument("image", type=Path)
    photo.add_argument("--calibration", type=Path, required=True, help="Directory with verified empty-bed references")
    args = parser.parse_args(argv)

    if args.command == "review-photo":
        row = {"kind": "completion_photo", "minute": 0, "frame": args.image.name}
        result = Analyzer(args.calibration, 100).observe(row, load_frame(args.image))
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.command == "evaluate":
        print(json.dumps(evaluate(args.run, args.labels), indent=2))
        return
    analyzer = Analyzer(args.calibration, args.max_gap_seconds, args.detachment_lookback_seconds)
    if args.command == "collect":
        if args.interval_seconds <= 0:
            parser.error("--interval-seconds must be positive")
        collect(args.host, args.output, analyzer, duration_hours=args.hours, interval=args.interval_seconds)
    else:
        replay(args.source, args.output, analyzer, follow=args.command == "watch",
               poll_seconds=getattr(args, "poll_seconds", 5))


if __name__ == "__main__":
    main()
