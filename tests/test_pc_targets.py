"""pc/npuforge_pc.py targets: the --target list, find_target and target_config.

convert() used to split --target on every comma, so `custom:arch=73,soc=68` became the two
specs `custom:arch=73` and `soc=68` and stopped on "a custom target needs ...": a custom
target (an SoC model or VTCM size not in TARGETS, such as a 4 MB 8s Gen 3) could not be
built at all. split_targets keeps a custom spec's key=value parts together."""
import argparse
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("npuforge_pc", ROOT / "pc/npuforge_pc.py")
PC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PC)

HTP_CONFIG = '{"graphs":[{"graph_names":["unet"],"vtcm_mb":8,"O":3}],' \
             '"devices":[{"dsp_arch":"v79","soc_model":69}]}'


def targets(spec):
    return [PC.find_target(t) for t in PC.split_targets(spec)]


class TargetListTest(unittest.TestCase):
    def test_a_custom_spec_sits_in_the_list_between_plain_ids(self):
        got = targets("v73_2mb,custom:arch=73,soc=68,vtcm=4,fp16=0,v79")
        self.assertEqual([t.id for t in got], ["v73_2mb", "v73_soc68_4mb", "v79"])
        custom = got[1]
        self.assertEqual((custom.arch, custom.soc, custom.vtcm, custom.fp16), (73, 68, 4, False))

    def test_plain_lists_parse_as_before(self):
        self.assertEqual([t.id for t in targets("v79,v73")], ["v79", "v73"])
        self.assertEqual([t.id for t in targets(" v79 , ,v75,")], ["v79", "v75"])

    def test_two_custom_specs_stay_apart(self):
        got = targets("custom:arch=73,soc=68,vtcm=4,custom:arch=69,soc=36")
        self.assertEqual([t.id for t in got], ["v73_soc68_4mb", "v69_soc36"])

    def test_the_8s_gen_4_target(self):
        t = PC.find_target("v73_nofp16")
        self.assertEqual((t.arch, t.soc, t.vtcm, t.fp16), (73, 85, 8, False))

    def test_a_custom_spec_without_its_soc_is_still_refused(self):
        with self.assertRaises(PC.Failure) as caught:
            targets("custom:arch=73,vtcm=4")
        self.assertIn("a custom target needs", str(caught.exception))


class TargetConfigTest(unittest.TestCase):
    def test_arch_soc_and_vtcm_are_rewritten(self):
        out = PC.target_config(HTP_CONFIG, PC.find_target("custom:arch=73,soc=68,vtcm=4,fp16=0"))
        self.assertIn('"dsp_arch":"v73"', out)
        self.assertIn('"soc_model":68', out)
        self.assertIn('"vtcm_mb":4', out)
        self.assertIn('"O":3', out)

    def test_a_config_without_a_key_is_refused(self):
        with self.assertRaises(PC.Failure):
            PC.target_config('{"dsp_arch":"v79","soc_model":69}', PC.find_target("v79"))


class ConvertUsesTheTargetListTest(unittest.TestCase):
    def test_convert_takes_a_custom_target_in_the_list(self):
        original = PC.Kit
        PC.Kit = lambda root: argparse.Namespace(root=root)  # no kit on a test host
        try:
            with tempfile.TemporaryDirectory() as kit:
                missing = os.path.join(kit, "nonexistent.safetensors")
                try:
                    rc = PC.main(["convert", missing, "--target", "custom:arch=73,soc=68,vtcm=4,fp16=0",
                                  "--kit", kit])
                    err = "main returned %r" % rc
                except (OSError, PC.Failure) as e:
                    err = str(e)
        finally:
            PC.Kit = original
        # Past the targets, convert() opens the checkpoint next: that is the failure wanted.
        self.assertNotIn("a custom target needs", err)
        self.assertIn("nonexistent.safetensors", err)


if __name__ == "__main__":
    unittest.main()
