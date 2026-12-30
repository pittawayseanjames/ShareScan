"""Shared argument handling for ShareScan command-line programs."""
from __future__ import annotations

import argparse
from datetime import date
import math
import re
import sys


def add_input(parser, name, *, many=False, required=True, help=None):
    """Add a named-only input option; ShareScan commands do not accept positionals."""
    parser.add_argument("--" + name, dest=name, nargs="+" if many else None,
                        required=required, help=help)


class HelpParser(argparse.ArgumentParser):
    def __init__(self, *args, examples=None, **kwargs):
        kwargs.setdefault("allow_abbrev", False)
        kwargs.setdefault("formatter_class", argparse.RawDescriptionHelpFormatter)
        if examples:
            old_epilog = kwargs.get("epilog")
            kwargs["epilog"] = (f"{old_epilog}\n\n" if old_epilog else "") + "Examples:\n" + examples
        super().__init__(*args, **kwargs)

    def add_subparsers(self, **kwargs):
        kwargs.setdefault("title", "commands")
        return super().add_subparsers(**kwargs)

    def add_argument(self, *args, **kwargs):
        if kwargs.get("default") != "" and any(a in ("--date", "--as-of", "--from", "--to", "--since") for a in args):
            kwargs.setdefault("type", iso_date)
        if kwargs.get("type") is float:
            kwargs["type"] = finite_float
        if kwargs.get("type") is int and any(
            a in ("--threads", "--wks", "--depth", "--checkpoint-every", "--last",
                  "--train-years", "--confirm-years") for a in args
        ):
            kwargs["type"] = positive_int
        return super().add_argument(*args, **kwargs)

    def _subparsers_list(self):
        return [a for a in self._actions if isinstance(a, argparse._SubParsersAction)]

    def _display_actions(self, text):
        for sub in self._subparsers_list():
            names = list(sub.choices)
            plain = "{" + ",".join(names) + "}"
            text = text.replace(plain, "{" + ",".join("--" + n for n in names) + "}")
            for name in names:
                text = re.sub(r"(?m)^(    )" + re.escape(name) + r"(?=\s|$)",
                              r"\1--" + name, text)
        return text

    def format_help(self):
        return self._display_actions(super().format_help())

    def format_usage(self):
        return self._display_actions(super().format_usage())

    def error(self, message):
        self.print_usage(sys.stderr)
        self._print_message(f"\nError: {message}\n\n", sys.stderr)
        self.print_help(sys.stderr)
        self.exit(2)

    def parse_args(self, args=None, namespace=None):
        args = list(sys.argv[1:] if args is None else args)
        subs = self._subparsers_list()
        for sub in subs:
            if args and args[0] in sub.choices:
                self.error(f"command '{args[0]}' must be written as '--{args[0]}'")
            aliases = {"--" + name: name for name in sub.choices}
            args = [aliases.get(arg, arg) for arg in args]
            for name, child in sub.choices.items():
                child.prog = f"{self.prog} --{name}"
        return super().parse_args(args, namespace)


def iso_date(value):
    try:
        if date.fromisoformat(value).isoformat() != value:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("expected YYYY-MM-DD") from None
    return value


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("expected a finite number")
    return number


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number
