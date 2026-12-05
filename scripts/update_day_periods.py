"""Write weclone/data/chat_parsers/whatsapp/day_periods.json: the words a phone writes next to a 12-hour time ("PM",
"下午", "晚上", "오후"), each with the hours of the day it stands for.

A phone formats times in its language's way, and takes these words from the Unicode CLDR: both the AM/PM marker and
the flexible day periods some languages use instead (Chinese splits the day into 凌晨, 早上, 上午, 中午, 下午, 晚上).
So the table is every such word of every CLDR locale, read from the CLDR copy babel ships. Words are stored as
`day_period_key` makes them, the way the parser looks them up. Run again when babel's CLDR moves on:

uv run --with babel python scripts/update_day_periods.py
"""

import json
import re
import sys
from collections import defaultdict
from datetime import time
from pathlib import Path

from babel import Locale, __version__, localedata
from babel.core import get_cldr_version
from babel.dates import format_time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weclone.data.chat_parsers.whatsapp.export import DAY_PERIODS_FILE, day_period_key  # noqa: E402

# Both markers, abbreviated and wide.
PATTERNS = ("a", "aaaa", "B", "BBBB")


def main() -> None:
    hours: dict[str, set[int]] = defaultdict(set)
    for identifier in localedata.locale_identifiers():
        locale = Locale.parse(identifier)
        for pattern in PATTERNS:
            for hour in range(24):
                for minute in (0, 30):
                    try:
                        word = format_time(time(hour, minute), pattern, locale=locale)
                    except ValueError:
                        # A few locales' data names no word for some period.
                        continue
                    if word and not re.search(r"\d", word):
                        hours[day_period_key(word)].add(hour)
    table = {
        "source": f"CLDR {get_cldr_version()} through babel {__version__}",
        # One character per hour of the day from 00 to 23: 1 where the word is used.
        "periods": {
            word: "".join("1" if hour in used else "0" for hour in range(24))
            for word, used in sorted(hours.items())
            if word
        },
    }
    DAY_PERIODS_FILE.write_text(json.dumps(table, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    print(f"{len(table['periods'])} words written to {DAY_PERIODS_FILE}")


if __name__ == "__main__":
    main()
