"""Tiny PDF object-syntax parser (enough to read /VP, /Measure, /LGIDict georeferencing dictionaries)."""
from __future__ import annotations

import re
from typing import Any, Optional

_DELIM = set("()<>[]{}/%")
_WS = set(" \t\r\n\f\x00")


class Ref:
    def __init__(self, num: int, gen: int = 0):
        self.num, self.gen = num, gen

    def __repr__(self):
        return f"Ref({self.num})"


class Name(str):
    pass


class _Parser:
    def __init__(self, s: str):
        self.s, self.i = s, 0

    def ws(self):
        s = self.s
        while self.i < len(s):
            c = s[self.i]
            if c in _WS:
                self.i += 1
            elif c == "%":
                while self.i < len(s) and s[self.i] not in "\r\n":
                    self.i += 1
            else:
                break

    def value(self) -> Any:
        self.ws()
        s = self.s
        if self.i >= len(s):
            return None
        c = s[self.i]
        if s.startswith("<<", self.i):
            self.i += 2
            d = {}
            while True:
                self.ws()
                if s.startswith(">>", self.i):
                    self.i += 2
                    return d
                if self.i >= len(s):
                    return d
                k = self.value()
                v = self.value()
                if isinstance(k, str):
                    d[str(k)] = v
        if c == "[":
            self.i += 1
            arr = []
            while True:
                self.ws()
                if self.i >= len(s):
                    return arr
                if s[self.i] == "]":
                    self.i += 1
                    return self._refs(arr)
                arr.append(self.value())
        if c == "/":
            j = self.i + 1
            while j < len(s) and s[j] not in _WS and s[j] not in _DELIM:
                j += 1
            name = Name(s[self.i + 1:j])
            self.i = j
            return name
        if c == "(":
            return self._string()
        if c == "<":
            j = s.find(">", self.i)
            hx = re.sub(r"\s", "", s[self.i + 1:j])
            self.i = j + 1
            try:
                return bytes.fromhex(hx + ("0" if len(hx) % 2 else "")).decode("latin-1")
            except ValueError:
                return hx
        m = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)").match(s, self.i)
        if m:
            self.i = m.end()
            txt = m.group(0)
            # indirect reference "n g R"
            m2 = re.compile(r"\s+(\d+)\s+R\b").match(s, self.i)
            if m2 and re.fullmatch(r"\d+", txt):
                self.i = m2.end()
                return Ref(int(txt), int(m2.group(1)))
            return float(txt) if ("." in txt) else int(txt)
        m = re.compile(r"(true|false|null)").match(s, self.i)
        if m:
            self.i = m.end()
            return {"true": True, "false": False, "null": None}[m.group(1)]
        self.i += 1
        return None

    def _refs(self, arr):
        return arr

    def _string(self) -> str:
        s = self.s
        self.i += 1
        depth, out = 1, []
        while self.i < len(s):
            c = s[self.i]
            if c == "\\" and self.i + 1 < len(s):
                n = s[self.i + 1]
                out.append({"n": "\n", "r": "\r", "t": "\t", "(": "(", ")": ")", "\\": "\\"}.get(n, n))
                self.i += 2
                continue
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    self.i += 1
                    break
            out.append(c)
            self.i += 1
        return "".join(out)


def parse(text: str) -> Any:
    return _Parser(text).value()


def resolve(doc, obj: Any, depth: int = 0) -> Any:
    """Replace Ref objects by their (parsed) values, recursively."""
    if depth > 12:
        return obj
    if isinstance(obj, Ref):
        try:
            return resolve(doc, parse(doc.xref_object(obj.num, compressed=False)), depth + 1)
        except Exception:
            return None
    if isinstance(obj, dict):
        return {k: resolve(doc, v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        return [resolve(doc, v, depth + 1) for v in obj]
    return obj


def get_key(doc, xref: int, key: str) -> Optional[Any]:
    """Parsed + resolved value of `key` in object `xref` (None if missing)."""
    try:
        typ, val = doc.xref_get_key(xref, key)
    except Exception:
        return None
    if typ in (None, "null") or val in (None, "", "null"):
        return None
    if typ == "xref":
        try:
            return resolve(doc, Ref(int(val.split()[0])))
        except Exception:
            return None
    return resolve(doc, parse(val))


def nums(v) -> list:
    if not isinstance(v, list):
        return []
    out = []
    for x in v:
        if isinstance(x, (int, float)):
            out.append(float(x))
    return out
