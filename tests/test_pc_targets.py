"""PC kit (pc/npuforge_pc.py): the target table and --target parsing. The 8s Gen 3 (SM8635) has
4 MB VTCM, so it gets a v73_4mb target; a custom target must survive the comma list (the list was
split at every comma, which cut "custom:arch=73,soc=68,vtcm=4" into pieces).
Standard library only; no QAIRT, model or device is needed."""
import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("npuforge_pc", ROOT / "pc" / "npuforge_pc.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)


class PcTargetsTest(unittest.TestCase):

    def test_v73_4mb_is_soc_68_with_4_mb_and_no_fp16(self):
        t = pc.find_target("v73_4mb")
        self.assertEqual((t.arch, t.soc, t.vtcm, t.fp16), (73, 68, 4, False))
        self.assertIn("SM8635", t.chips)

    def test_v73_2mb_no_longer_names_the_8s_gen_3(self):
        t = pc.find_target("v73_2mb")
        self.assertEqual((t.arch, t.soc, t.vtcm, t.fp16), (73, 68, 2, False))
        self.assertNotIn("SM8635", t.chips)

    def test_a_custom_target_keeps_its_commas(self):
        ts = pc.parse_targets("custom:arch=73,soc=68,vtcm=4,fp16=0,v79")
        self.assertEqual(len(ts), 2)
        self.assertEqual((ts[0].id, ts[0].arch, ts[0].soc, ts[0].vtcm, ts[0].fp16),
                         ("v73_soc68_4mb", 73, 68, 4, False))
        self.assertEqual(ts[1].id, "v79")

    def test_a_custom_target_after_a_named_one(self):
        ts = pc.parse_targets("v79, custom:arch=73,soc=68,vtcm=4")
        self.assertEqual([t.id for t in ts], ["v79", "v73_soc68_4mb"])

    def test_a_custom_target_for_a_soc_without_fp16_has_it_off(self):
        # 68 SM8635, 85 SM8735, 73 SM7635, 70 SM7675, 86 SM7750.
        for soc in (68, 85, 73, 70, 86):
            self.assertFalse(pc.find_target("custom:arch=73,soc=%d,vtcm=2" % soc).fp16, soc)
        self.assertTrue(pc.find_target("custom:arch=73,soc=43").fp16)
        self.assertTrue(pc.find_target("custom:arch=73,soc=73,fp16=1").fp16)

    def test_the_table_agrees_with_the_socs_without_fp16(self):
        for t in pc.TARGETS:
            if t.soc in pc.NO_FP16_SOCS:
                self.assertFalse(t.fp16, t.id)

    def test_a_plain_list(self):
        self.assertEqual([t.id for t in pc.parse_targets("v79,v75,v73_2mb")], ["v79", "v75", "v73_2mb"])

    def test_no_target_is_refused(self):
        for spec in ("", " , ", None):
            with self.assertRaises(pc.Failure):
                pc.parse_targets(spec)

    def test_an_unknown_target_is_refused(self):
        with self.assertRaises(pc.Failure):
            pc.parse_targets("v79,v99")


class V85TargetTest(unittest.TestCase):
    def test_v85_is_the_soc_qairt_names_sm8975_and_says_untested(self):
        t = pc.find_target("v85")
        self.assertEqual((t.arch, t.soc, t.vtcm, t.fp16), (85, 103, 8, True))
        self.assertIn("UNTESTED", t.note)

    def test_no_two_targets_with_one_soc_ask_for_different_archs(self):
        # The SoC number decides the HTP: a second arch on one SoC would silently compile the first.
        archs = {}
        for t in pc.TARGETS:
            self.assertEqual(archs.setdefault(t.soc, t.arch), t.arch, t.id)


if __name__ == "__main__":
    unittest.main()
