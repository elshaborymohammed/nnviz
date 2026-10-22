"""``python -m nnviz [topic]`` prints the option reference."""
import sys

from .reference import help_text


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] in ("-h", "--help"):
        args = []
    try:
        print(help_text(args[0] if args else None))
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
