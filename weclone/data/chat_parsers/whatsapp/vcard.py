"""Contact names from the phone's address book exported as vCard (.vcf), matched to WhatsApp numbers.

An address book keeps numbers as they were typed, often without the country code, and WhatsApp keeps them with it.
A number therefore matches when its digits end with the contact's digits, less the zeros (or one trunk digit) a
national number starts with. The longest such match wins, and at least MIN_DIGITS digits must match.
"""

import quopri
import re

MIN_DIGITS = 7


def _lines(text: str) -> list[str]:
    """Logical lines: folded ones (continued by a leading space) and quoted-printable ones (ending in "=") joined."""
    lines: list[str] = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if lines and line[:1] in (" ", "\t"):
            lines[-1] += line[1:]
        elif lines and lines[-1].endswith("=") and "QUOTED-PRINTABLE" in lines[-1].split(":", 1)[0].upper():
            lines[-1] = lines[-1][:-1] + line
        else:
            lines.append(line)
    return lines


def _value(params: list[str], value: str) -> str:
    upper = [param.upper() for param in params]
    if "ENCODING=QUOTED-PRINTABLE" in upper or "QUOTED-PRINTABLE" in upper:
        charset = next(
            (param.split("=", 1)[1] for param in params if param.upper().startswith("CHARSET=")), "utf-8"
        )
        return quopri.decodestring(value.encode("ascii", "replace")).decode(charset, "replace")
    return value.replace("\\,", ",").replace("\\;", ";")


def _full_name(family: str, given: str) -> str:
    """A name from its parts, in the order its script writes them: family name first and no space in Chinese,
    Japanese and Korean, given name first otherwise."""
    if re.search(r"[\u1100-\u11ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff]", family + given):
        return family + given
    return " ".join(part for part in (given, family) if part)


def contacts(text: str) -> list[tuple[str, list[str]]]:
    """(name, phone numbers as digits) of each card that has both."""
    found = []
    name, numbers, family = "", [], ""
    for line in _lines(text):
        head, colon, value = line.partition(":")
        if not colon:
            continue
        prop, *params = head.split(";")
        prop = prop.rsplit(".", 1)[-1].upper()
        if prop == "BEGIN":
            name, numbers, family = "", [], ""
        elif prop == "FN":
            name = _value(params, value).strip()
        elif prop == "N":
            parts = [part.strip() for part in _value(params, value).split(";")] + ["", ""]
            family = _full_name(parts[0], parts[1])
        elif prop == "TEL":
            digits = re.sub(r"\D", "", value)
            if value.strip().startswith("+"):
                numbers.append(digits)
            elif digits:
                numbers.append(digits[2:] if digits.startswith("00") else digits)
        elif prop == "END" and (name or family) and numbers:
            found.append((name or family, numbers))
    return found


def names(texts: list[str]) -> dict[str, str]:
    """The contacts of every vCard file, as digits (as the card has them) → name."""
    result: dict[str, str] = {}
    for text in texts:
        for name, numbers in contacts(text):
            for number in numbers:
                result.setdefault(number, name)
    return result


def find(number: str, book: dict[str, str]) -> str:
    """The name of the contact whose digits a WhatsApp number ends with, or ""."""
    best, best_length = "", 0
    for digits, name in book.items():
        national = digits.lstrip("0")
        for tail in (national, national[1:]):
            if len(tail) >= MIN_DIGITS and number.endswith(tail) and len(tail) > best_length:
                best, best_length = name, len(tail)
                break
    return best
