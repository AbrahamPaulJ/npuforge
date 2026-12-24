"""PC kit (pc/npuforge_pc.py): download() of a pinned file (the SDXL VAE source, 335 MB, and the
inpaint difference files, 1.7 GB and 5.1 GB) when the line is poor or a run was stopped.

- A server that closes early ends `r.read()` with b"" and no exception (http.client says so in its
  source). The partial file was then taken for the whole download, failed the size check and was
  DELETED, so every run started from zero.
- A `.part` that already holds every byte (a run stopped during the SHA-256 check) was resumed with
  `Range: bytes=<size>-`, which every host answers with HTTP 416, on every run.

No network: urlopen is replaced by hosts made here. Standard library only; runs on Windows too."""
import contextlib
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest
import urllib.error


ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("npuforge_pc", ROOT / "pc" / "npuforge_pc.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)

DATA = bytes(range(256)) * 40  # 10,240 bytes
SPEC = {"name": "file.safetensors", "path": "owner/repo/resolve/main/file.safetensors",
        "size": len(DATA), "sha256": hashlib.sha256(DATA).hexdigest()}


class Response(io.BytesIO):
    """What urlopen returns: a body to read() and a status."""

    def __init__(self, body, status):
        super().__init__(body)
        self.status = status


class Hosts:
    """Stands in for urllib.request.urlopen. Each host serves DATA from the Range asked for, cut
    after `limit[host]` bytes of this response (a connection that closes early), or fails."""

    def __init__(self, limit=None, data=DATA, ignore_range=False):
        self.limit, self.data, self.ignore_range = limit or {}, data, ignore_range
        self.requests = []  # (host, first byte asked for)

    def __call__(self, request, timeout=None):
        host = request.full_url.split("/")[2]
        value = request.get_header("Range")
        start = int(value[len("bytes="):-1]) if value else 0
        self.requests.append((host, start))
        if start >= len(self.data):  # what Hugging Face answers past the end
            raise urllib.error.HTTPError(request.full_url, 416, "Requested Range Not Satisfiable", None, None)
        if isinstance(self.limit.get(host), Exception):
            raise self.limit[host]
        if self.ignore_range:
            start = 0
        body = self.data[start:]
        if host in self.limit:
            body = body[:self.limit[host]]
        return Response(body, 206 if value and not self.ignore_range else 200)


class PcDownloadTest(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="pc-download-")
        self.addCleanup(self.directory.cleanup)
        self.cache = self.directory.name
        self.dst = os.path.join(self.cache, SPEC["name"])
        self.part = self.dst + ".part"
        self.saved = (pc.urllib.request.urlopen, pc.HF_HOSTS)
        self.addCleanup(self.restore)
        pc.HF_HOSTS = ["https://first.invalid", "https://second.invalid"]

    def restore(self):
        pc.urllib.request.urlopen, pc.HF_HOSTS = self.saved

    def download(self, hosts):
        pc.urllib.request.urlopen = hosts
        with contextlib.redirect_stdout(io.StringIO()):
            return pc.download(SPEC, self.cache)

    def read(self, path):
        with open(path, "rb") as f:
            return f.read()

    def test_a_whole_download_is_checked_and_stamped(self):
        hosts = Hosts()
        self.assertEqual(self.download(hosts), self.dst)
        self.assertEqual(self.read(self.dst), DATA)
        self.assertFalse(os.path.exists(self.part))
        self.assertEqual(hosts.requests, [("first.invalid", 0)])
        # The second call trusts the stamp: no request and no read of the file.
        again = Hosts(limit={"first.invalid": OSError("no request expected")})
        self.assertEqual(self.download(again), self.dst)
        self.assertEqual(again.requests, [])

    def test_an_early_close_keeps_the_bytes_and_the_next_host_resumes(self):
        hosts = Hosts(limit={"first.invalid": 4000})
        self.assertEqual(self.download(hosts), self.dst)
        self.assertEqual(self.read(self.dst), DATA)
        self.assertEqual(hosts.requests, [("first.invalid", 0), ("second.invalid", 4000)])

    def test_two_early_closes_keep_the_part_for_the_next_run(self):
        hosts = Hosts(limit={"first.invalid": 4000, "second.invalid": 3000})
        with self.assertRaises(pc.Failure) as failure:
            self.download(hosts)
        self.assertIn("rerun to resume", str(failure.exception))
        self.assertIn("closed after 7000 of 10240 bytes", str(failure.exception))
        self.assertEqual(self.read(self.part), DATA[:7000], "the partial file must survive")
        # The next run asks only for the rest.
        rerun = Hosts()
        self.assertEqual(self.download(rerun), self.dst)
        self.assertEqual(rerun.requests, [("first.invalid", 7000)])
        self.assertEqual(self.read(self.dst), DATA)

    def test_an_error_on_the_first_host_still_falls_to_the_mirror(self):
        hosts = Hosts(limit={"first.invalid": ConnectionResetError("reset")})
        self.assertEqual(self.download(hosts), self.dst)
        self.assertEqual(hosts.requests, [("first.invalid", 0), ("second.invalid", 0)])

    def test_a_complete_part_is_checked_without_a_request(self):
        with open(self.part, "wb") as f:
            f.write(DATA)  # a run stopped during the SHA-256 check
        hosts = Hosts()
        self.assertEqual(self.download(hosts), self.dst)
        self.assertEqual(hosts.requests, [], "asking for bytes past the end gives HTTP 416 on every run")
        self.assertEqual(self.read(self.dst), DATA)
        self.assertFalse(os.path.exists(self.part))

    def test_a_complete_part_with_wrong_bytes_is_removed(self):
        with open(self.part, "wb") as f:
            f.write(b"\0" * len(DATA))
        hosts = Hosts()
        with self.assertRaises(pc.Failure) as failure:
            self.download(hosts)
        self.assertIn("failed verification", str(failure.exception))
        self.assertFalse(os.path.exists(self.part))
        self.assertFalse(os.path.exists(self.dst))
        # The run after that starts clean.
        self.assertEqual(self.download(hosts), self.dst)
        self.assertEqual(hosts.requests, [("first.invalid", 0)])

    def test_a_part_longer_than_the_file_starts_again(self):
        with open(self.part, "wb") as f:
            f.write(DATA + b"extra")
        hosts = Hosts()
        self.assertEqual(self.download(hosts), self.dst)
        self.assertEqual(hosts.requests, [("first.invalid", 0)])
        self.assertEqual(self.read(self.dst), DATA)

    def test_a_host_that_ignores_the_range_rewrites_the_part(self):
        with open(self.part, "wb") as f:
            f.write(DATA[:5000])
        hosts = Hosts(ignore_range=True)
        self.assertEqual(self.download(hosts), self.dst)
        self.assertEqual(hosts.requests, [("first.invalid", 5000)])
        self.assertEqual(self.read(self.dst), DATA)

    def test_wrong_bytes_of_the_right_size_fail_the_check(self):
        hosts = Hosts(data=b"\1" * len(DATA))
        with self.assertRaises(pc.Failure) as failure:
            self.download(hosts)
        self.assertIn("failed verification", str(failure.exception))
        self.assertFalse(os.path.exists(self.part))
        self.assertFalse(os.path.exists(self.dst))


if __name__ == "__main__":
    unittest.main()
