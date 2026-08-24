#!/usr/bin/env python
"""Django's command-line utility.

Present so that ``makemigrations``, ``migrate``, ``dbshell`` and the admin work
exactly the way anyone who has used Django expects, which is the entire reason
this project moved onto it.

Day-to-day operation still goes through ``apex`` — ``apex trade``, ``apex web``,
``apex backtest``. This is for schema work and for the shell.
"""

from __future__ import annotations

import os
import sys


def main() -> None:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "apex.settings")
    from django.core.management import execute_from_command_line

    execute_from_command_line(sys.argv)


if __name__ == "__main__":
    main()
