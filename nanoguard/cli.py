"""NanoGuard CLI — prompt injection scanner."""

import argparse
import json
import sys


def main():
    parser = argparse.ArgumentParser(
        prog="nanoguard",
        description="NanoGuard — fast, local prompt injection detection",
    )
    subparsers = parser.add_subparsers(dest="command")

    # scan command
    scan_p = subparsers.add_parser("scan", help="Scan text for prompt injection")
    scan_p.add_argument("text", nargs="?", default=None, help="Text to scan (use - for stdin)")
    scan_p.add_argument("--json", action="store_true", help="JSON output")
    scan_p.add_argument("--threshold", type=float, default=0.5, help="Classification threshold (default: 0.5)")
    scan_p.add_argument("--device", default="auto", help="Device: cpu, cuda, auto (default: auto)")

    # info command
    subparsers.add_parser("info", help="Show model information")

    args = parser.parse_args()

    if args.command == "scan":
        _cmd_scan(args)
    elif args.command == "info":
        _cmd_info(args)
    else:
        parser.print_help()
        sys.exit(1)


def _cmd_scan(args):
    text = args.text
    if text is None or text == "-":
        text = sys.stdin.read().strip()
    if not text:
        print("Error: no text provided", file=sys.stderr)
        sys.exit(1)

    from nanoguard import NanoGuard
    ng = NanoGuard(device=args.device, threshold=args.threshold)
    result = ng.scan(text)

    if args.json:
        print(json.dumps({
            "label": result.label,
            "confidence": round(result.confidence, 4),
            "is_injection": result.is_injection,
            "injection_score": round(result.injection_score, 4),
            "inference_ms": round(result.inference_ms, 1),
        }))
    else:
        label_upper = result.label.upper()
        print(f"{label_upper} (confidence: {result.confidence:.4f})")


def _cmd_info(args):
    from nanoguard import NanoGuard
    ng = NanoGuard(device="cpu")
    info = ng.info()
    print(f"NanoGuard v{info['version']}")
    print(f"Parameters: {info['params_M']:.1f}M")
    print(f"Architecture: {info['config']['n_layer']}L / {info['config']['n_head']}H / {info['config']['n_embd']}D")
    print(f"Max sequence: {info['config']['sequence_len']} tokens")
    print(f"Device: {info['device']}")
    if info.get("metrics"):
        m = info["metrics"]
        if "val_f1" in m:
            print(f"Val F1: {m['val_f1']:.4f}")
        if "val_accuracy" in m:
            print(f"Val Accuracy: {m['val_accuracy']:.4f}")
