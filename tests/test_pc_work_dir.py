"""PC kit (pc/npuforge_pc.py): the work directory. convert() deletes it before the run and again
after it, and `--work` took any folder: `--work /mnt/d/scratch`, `--work .` or the folder that
holds the checkpoints lost everything in them, with no warning (the option's help said only
"work directory"). A folder named with --work must now be new, empty, or an earlier run's own.
Standard library only; no kit, QAIRT, model or device is needed; runs on Windows too."""
import argparse
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("npuforge_pc", ROOT / "pc" / "npuforge_pc.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)


class PrepareWorkTest(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="pc-work-")
        self.addCleanup(self.directory.cleanup)
        self.root = os.path.realpath(self.directory.name)

    def folder(self, name, files=()):
        path = os.path.join(self.root, name)
        os.makedirs(path)
        for f in files:
            os.makedirs(os.path.dirname(os.path.join(path, f)), exist_ok=True)
            with open(os.path.join(path, f), "w") as out:
                out.write("mine")
        return path

    def test_a_new_folder_is_created(self):
        path = os.path.join(self.root, "a", "new one")
        self.assertEqual(pc.prepare_work(path, True), path)
        self.assertEqual(os.listdir(path), [])

    def test_an_empty_folder_is_taken(self):
        path = self.folder("empty")
        self.assertEqual(pc.prepare_work(path, True), path)
        self.assertEqual(os.listdir(path), [])

    def test_a_folder_with_other_files_is_refused_and_keeps_them(self):
        path = self.folder("scratch", ["model.safetensors", "notes.txt", "photos/a.jpg", "z.bin"])
        with self.assertRaises(pc.Failure) as refused:
            pc.prepare_work(path, True)
        message = str(refused.exception)
        self.assertIn("holds 4 other file(s) or folder(s) (model.safetensors, notes.txt, photos, ...)", message)
        self.assertIn("new or empty folder", message)
        self.assertIn(os.path.join(path, "npuforge-work"), message)
        self.assertEqual(sorted(os.listdir(path)), ["model.safetensors", "notes.txt", "photos", "z.bin"])
        self.assertTrue(os.path.isfile(os.path.join(path, "photos", "a.jpg")))

    def test_the_folder_of_an_earlier_run_is_emptied(self):
        # Kept with --keep-work, or left by a run that was killed: conversion.log marks it as ours.
        path = self.folder("kept", ["conversion.log", "unet.pack", "components/clip.mnn"])
        self.assertEqual(pc.prepare_work(path, True), path)
        self.assertEqual(os.listdir(path), [])

    def test_a_file_is_refused(self):
        path = os.path.join(self.folder("d"), "model.safetensors")
        with open(path, "w") as f:
            f.write("mine")
        with self.assertRaises(pc.Failure) as refused:
            pc.prepare_work(path, True)
        self.assertIn("is a file", str(refused.exception))
        self.assertTrue(os.path.isfile(path))

    def test_the_default_folder_is_the_kits_own_and_is_emptied(self):
        # <out>/.npuforge-work-<name>: not named by the user, so a leftover without a log still goes.
        path = self.folder(".npuforge-work-model", ["unet.pack"])
        self.assertEqual(pc.prepare_work(path, False), path)
        self.assertEqual(os.listdir(path), [])

    @unittest.skipUnless(hasattr(os, "symlink"), "needs symbolic links")
    def test_a_link_to_an_empty_folder_on_another_disk_works(self):
        target = self.folder("other disk")
        link = os.path.join(self.root, "link")
        try:
            os.symlink(target, link, target_is_directory=True)
        except OSError as e:  # Windows without the privilege
            self.skipTest("cannot create a symbolic link here: %s" % e)
        self.assertEqual(pc.prepare_work(link, True), target)
        self.assertTrue(os.path.isdir(target))


class ConvertRefusesBeforeDeletingTest(unittest.TestCase):
    """Through main(): the refusal comes before anything in the folder is touched."""

    def test_work_pointing_at_the_checkpoints_folder_loses_nothing(self):
        saved = (pc.Kit, pc.read_header, pc.plan)
        model = argparse.Namespace(is_sdxl=False, name="SD15")
        pc.Kit = lambda root: argparse.Namespace(root=root, info={})  # no kit on a test host
        pc.read_header = lambda path: {}
        pc.plan = lambda args, kit, header: {"model": model}
        try:
            with tempfile.TemporaryDirectory(prefix="pc-work-") as folder:
                checkpoint = os.path.join(folder, "model.safetensors")
                other = os.path.join(folder, "another model.safetensors")
                for path in (checkpoint, other):
                    with open(path, "wb") as f:
                        f.write(b"weights")
                errors = io.StringIO()
                with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
                    rc = pc.main(["convert", checkpoint, "--target", "v79", "--kit", folder,
                                  "--out", os.path.join(folder, "exports"), "--work", folder])
                self.assertEqual(rc, 1)
                self.assertIn("holds 3 other file(s) or folder(s)", errors.getvalue())
                self.assertEqual(sorted(os.listdir(folder)), ["another model.safetensors", "exports", "model.safetensors"])
                with open(checkpoint, "rb") as f:
                    self.assertEqual(f.read(), b"weights")
        finally:
            pc.Kit, pc.read_header, pc.plan = saved


if __name__ == "__main__":
    unittest.main()
