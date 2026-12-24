"""The app's `extra_sizes_note` tells users which Nightmare Mobile reads 231-token prompts
(1.6.364, 512 x 512 only), in every language the app ships. It said "not yet" for three weeks
after Nightmare shipped the reader, so a stale or missing translation fails here. The note is
true only while the export still writes the `long_prompt` block Nightmare parses
(CustomModels.longPatchIf: `patch`, `text_tokens`), so that contract is checked too.
Standard library only; runs on Windows too."""
from pathlib import Path
import re
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "app/src/main/res"
CONVERTER = ROOT / "app/src/main/java/com/abrah/npuforge/Converter.kt"
STALE = ("does not have yet", "not usable yet", "пока нет", "尚不支持")


def strings(path):
    return {e.get("name"): "".join(e.itertext()) for e in ET.parse(path).getroot().iter("string")}


class LongPromptNoteTest(unittest.TestCase):
    def locales(self):
        found = sorted(RES.glob("values*/strings.xml"))
        self.assertIn(RES / "values/strings.xml", found)
        return found

    def test_every_language_names_the_nightmare_version(self):
        for path in self.locales():
            note = strings(path).get("extra_sizes_note")
            with self.subTest(locale=path.parent.name):
                self.assertIsNotNone(note, "extra_sizes_note missing")
                self.assertIn("1.6.364", note)
                self.assertIn("231", note)
                self.assertIn("77", note, "the extra sizes stay at 77 tokens")
                for size in ("512 × 512", "512 × 768", "768 × 512"):
                    self.assertIn(size, note)
                for phrase in STALE:
                    self.assertNotIn(phrase, note)
                self.assertNotIn("\u2014", note, "no em dashes in app text")

    def test_export_still_writes_the_block_nightmare_reads(self):
        source = CONVERTER.read_text(encoding="utf-8")
        self.assertRegex(source, r'const val LONG_PROMPT_PATCH = "231_masked\.patch"')
        # The block spans two string literals and holds a `${q(it)}`, so take it up to its mask.
        block = re.search(r'\\"long_prompt\\":\{(.*?encoder_attention_mask)', source, re.S)
        self.assertIsNotNone(block, "swap_features.json long_prompt block not found")
        for key in ("text_tokens", "chunk", "patch", "mask"):
            self.assertIn('\\"%s\\"' % key, block.group(1))


if __name__ == "__main__":
    unittest.main()
