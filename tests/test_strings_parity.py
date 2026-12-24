"""Every language the app ships has the same texts as English, with the same placeholders.

A text added to `values/strings.xml` alone is shown in English to Russian and Chinese users, and
nothing at build time says so. A translation whose placeholder differs is worse: `%1$d` where the
code passes a string throws when the text is shown (the refusal and failure messages are shown at
the end of a conversion). `values-zh` and `values-zh-rCN` are kept identical on purpose (a phone
set to Simplified Chinese with a region takes the second).
Standard library only; runs on Windows too."""
from pathlib import Path
import re
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "app/src/main/res"
PLACEHOLDER = re.compile(r"%(?:(\d+)\$)?[-#+ 0,(]*\d*(?:\.\d+)?([a-zA-Z%])")


def placeholders(text):
    """The format arguments a text takes, as a sorted list such as ['1$s', '2$d']."""
    return sorted("%s$%s" % (m.group(1) or "", m.group(2)) for m in PLACEHOLDER.finditer(text) if m.group(2) != "%")


def load(path):
    root = ET.parse(path).getroot()
    strings = {e.get("name"): ("".join(e.itertext()), e.get("formatted") != "false") for e in root.iter("string")}
    plurals = {e.get("name"): {i.get("quantity"): "".join(i.itertext()) for i in e.iter("item")}
               for e in root.iter("plurals")}
    return strings, plurals


class StringsParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.english = load(RES / "values/strings.xml")
        cls.others = {p.parent.name: load(p) for p in sorted(RES.glob("values-*/strings.xml"))}

    def test_the_app_ships_russian_and_both_chinese_folders(self):
        self.assertEqual(sorted(self.others), ["values-ru", "values-zh", "values-zh-rCN"])

    def test_every_language_has_every_text_and_no_other(self):
        strings, plurals = self.english
        for name, (theirs, their_plurals) in self.others.items():
            with self.subTest(locale=name):
                self.assertEqual(sorted(set(strings) - set(theirs)), [], "texts missing in " + name)
                self.assertEqual(sorted(set(theirs) - set(strings)), [], "texts only in " + name)
                self.assertEqual(sorted(plurals), sorted(their_plurals))

    def test_placeholders_match_english(self):
        strings, plurals = self.english
        for name, (theirs, their_plurals) in self.others.items():
            for key, (text, formatted) in strings.items():
                if not formatted or key not in theirs:
                    continue  # formatted="false": a literal percent sign, never a format call
                with self.subTest(locale=name, key=key):
                    self.assertEqual(placeholders(theirs[key][0]), placeholders(text))
            for key, items in plurals.items():
                for quantity, text in their_plurals.get(key, {}).items():
                    with self.subTest(locale=name, key=key, quantity=quantity):
                        self.assertEqual(placeholders(text), placeholders(items["other"]))

    def test_every_plural_has_its_other_form(self):
        for name, (_, plurals) in [("values", self.english)] + list(self.others.items()):
            for key, items in plurals.items():
                with self.subTest(locale=name, key=key):
                    self.assertIn("other", items)

    def test_the_two_chinese_folders_are_identical(self):
        self.assertEqual((RES / "values-zh/strings.xml").read_text(encoding="utf-8"),
                         (RES / "values-zh-rCN/strings.xml").read_text(encoding="utf-8"))

    def test_no_text_has_an_em_dash(self):
        for path in sorted(RES.glob("values*/strings.xml")):
            with self.subTest(locale=path.parent.name):
                self.assertNotIn("\u2014", path.read_text(encoding="utf-8"))

    def test_the_placeholder_reader_itself(self):
        self.assertEqual(placeholders("needs %1$d MB; %2$d MB is free, 40%% more"), ["1$d", "2$d"])
        self.assertEqual(placeholders("chip (%1$s)"), ["1$s"])
        self.assertEqual(placeholders("%d files"), ["$d"])
        self.assertEqual(placeholders("no arguments"), [])


if __name__ == "__main__":
    unittest.main()
