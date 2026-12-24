"""PC kit (pc/npuforge_pc.py): the work directory. The folder named with `--work` used to be deleted
before the run and again after it, with everything in it: the checkpoints, an earlier export, or with
`--out X --work X` the export just written, all with exit code 0. A run now makes a folder of its own
inside the named one and deletes only that. Whole conversions through main() on real folders, with the
kit's tools replaced by ones that write small files.
Standard library only; no kit, QAIRT, model or device is needed; runs on Windows too."""
import argparse
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("npuforge_pc", ROOT / "pc" / "npuforge_pc.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)


def write(path, text="mine"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


class WorkDirTest(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="pc-work-")
        self.addCleanup(directory.cleanup)
        self.root = os.path.realpath(directory.name)
        self.checkpoint = write(self.path("models", "model.safetensors"))
        self.during = lambda: None  # runs in the middle of a conversion
        model = pc.MODELS["SD15"]

        def clip(job, ckpt, clip_dir, model, out, loras):
            for c in model.components:
                write(os.path.join(out, c), "clip")

        def compile_(job, tdir, recording, component, target, out):
            self.during()
            return write(os.path.join(out, component + ".bin"), "context")

        plan = dict(model=model, inpaint_diff=False, swap_kept=None, swap_drop="", swap_inpaint=False, clip_skip=2,
                    clip_dir="", prediction="eps", prediction_source="default")
        for target, name, value in (
                (pc, "Kit", lambda root: argparse.Namespace(root=root, info={})),
                (pc, "read_header", lambda path: {}),
                (pc, "plan", lambda args, kit, header: plan),
                (pc, "markers", lambda *a: {}),
                (pc.Job, "clip", clip),
                (pc.Job, "pack", lambda job, tdir, ckpt, out, extra=None: write(out, "pack")),
                (pc.Job, "record", lambda job, tdir, pack, out, drop="": write(out, "recording")),
                (pc.Job, "compile", compile_)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def path(self, *parts):
        return os.path.join(self.root, *parts)

    def files(self):
        return sorted(os.path.relpath(os.path.join(r, f), self.root).replace(os.sep, "/")
                      for r, _, names in os.walk(self.root) for f in names)

    def convert(self, *options, checkpoint=None):
        text = io.StringIO()
        with contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
            rc = pc.main(["convert", checkpoint or self.checkpoint, "--target", "v79", "--kit", self.root] + list(options))
        return rc, text.getvalue()

    def test_work_and_out_that_are_the_same_or_nested_lose_nothing(self):
        # With the same new folder for both, the finished export was deleted and "done" printed.
        for i, (out, work) in enumerate((("X", "X"), ("X", "X/tmp"), ("X/exports", "X"))):
            for new in (True, False):
                with self.subTest(out=out, work=work, new=new):
                    top = "%d%s" % (i, new)
                    if not new:
                        for folder in (out, work):
                            write(self.path(top, folder, "old_v79.zip"))
                    before = self.files()
                    rc, text = self.convert("--out", self.path(top, out), "--work", self.path(top, work))
                    self.assertEqual(rc, 0, text)
                    self.assertEqual(self.files(), sorted(before + ["%s/%s/model_v79.zip" % (top, out)]))

    def test_a_work_folder_in_the_current_one_needs_no_out(self):
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        rc, text = self.convert("--work", "./tmp")
        self.assertEqual(rc, 0, text)
        self.assertEqual(self.files(), ["model_v79.zip", "models/model.safetensors"])

    def test_a_folder_the_run_made_goes_again_and_the_export_stays(self):
        rc, text = self.convert("--out", self.path("exports"), "--work", self.path("a", "new one"))
        self.assertEqual(rc, 0, text)
        self.assertEqual(self.files(), ["exports/model_v79.zip", "models/model.safetensors"])
        self.assertFalse(os.path.exists(self.path("a", "new one")))

    def test_an_empty_folder_of_the_user_stays(self):
        os.makedirs(self.path("empty"))
        self.assertEqual(self.convert("--out", self.path("exports"), "--work", self.path("empty"))[0], 0)
        self.assertEqual(os.listdir(self.path("empty")), [])

    def test_nothing_in_the_named_folder_is_lost(self):
        # The checkpoint, an earlier export and a log: the log used to mark all of it as the kit's own.
        checkpoint = write(self.path("scratch", "model.safetensors"))
        for name in ("old_v79.zip", "conversion.log", "unet.pack", "photos/a.jpg"):
            write(self.path("scratch", *name.split("/")))
        before = self.files()
        rc, text = self.convert("--out", self.path("exports"), "--work", self.path("scratch"), checkpoint=checkpoint)
        self.assertEqual(rc, 0, text)
        self.assertEqual(self.files(), sorted(before + ["exports/model_v79.zip"]))

    def test_a_file_saved_there_during_the_run_stays(self):
        self.during = lambda: write(self.path("w", "download.bin"))
        self.assertEqual(self.convert("--out", self.path("exports"), "--work", self.path("w"))[0], 0)
        self.assertEqual(os.listdir(self.path("w")), ["download.bin"])

    def test_a_kept_run_is_not_touched_by_the_next_one(self):
        options = ("--out", self.path("exports"), "--work", self.path("w"))
        self.assertEqual(self.convert("--keep-work", *options)[0], 0)
        kept, = os.listdir(self.path("w"))
        self.assertTrue(os.path.isfile(self.path("w", kept, "conversion.log")))
        write(self.path("w", kept, "model.safetensors"))
        before = self.files()
        rc, text = self.convert(*options)
        self.assertEqual(rc, 0, text)
        self.assertIn("1 folder(s) of earlier runs, which can be deleted: " + kept, text)
        self.assertEqual(self.files(), before)

    def test_a_run_that_fails_deletes_only_its_own_folder(self):
        write(self.path("scratch", "notes.txt"))

        def stop():
            raise pc.Failure("the compiler stopped")
        self.during = stop
        rc, text = self.convert("--out", self.path("exports"), "--work", self.path("scratch"))
        self.assertEqual(rc, 1)
        self.assertIn("the compiler stopped", text)
        self.assertEqual(os.listdir(self.path("scratch")), ["notes.txt"])

    def test_a_file_is_refused(self):
        rc, text = self.convert("--out", self.path("exports"), "--work", self.checkpoint)
        self.assertEqual(rc, 1)
        self.assertIn("is a file", text)
        self.assertEqual(self.files(), ["models/model.safetensors"])

    def test_the_default_folder_is_the_kits_own_and_is_emptied(self):
        write(self.path("exports", ".npuforge-work-model", "unet.pack"))
        self.assertEqual(self.convert("--out", self.path("exports"))[0], 0)
        self.assertEqual(self.files(), ["exports/model_v79.zip", "models/model.safetensors"])

    def test_a_checkpoint_in_the_default_folder_is_refused_and_kept(self):
        checkpoint = write(self.path("exports", ".npuforge-work-model", "model.safetensors"))
        rc, text = self.convert("--out", self.path("exports"), checkpoint=checkpoint)
        self.assertEqual(rc, 1)
        self.assertIn("move it out first", text)
        self.assertTrue(os.path.isfile(checkpoint))

    def test_a_link_to_a_folder_on_another_disk_works(self):
        write(self.path("other disk", "notes.txt"))
        try:
            os.symlink(self.path("other disk"), self.path("link"), target_is_directory=True)
        except OSError as e:  # Windows without the privilege
            self.skipTest("cannot create a symbolic link here: %s" % e)
        self.assertEqual(self.convert("--out", self.path("exports"), "--work", self.path("link"))[0], 0)
        self.assertEqual(os.listdir(self.path("other disk")), ["notes.txt"])


if __name__ == "__main__":
    unittest.main()
