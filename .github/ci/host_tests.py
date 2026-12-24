"""Run the host suite for app-tests.yml exactly as docs/TESTING.md does
(`python3 -m unittest discover -s tests -p 'test_*.py' -v`) and list what did not run.

A skipped test is easy to miss in a log of a hundred lines, and "OK" says nothing about it: the names and
reasons go to the log's end and to the job summary. Exit code 1 when a test failed or none was found."""
import os
import sys
import unittest

sys.path.insert(0, "")  # as `python -m unittest` has it
result = unittest.main(module=None, exit=False,
                       argv=["unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"]).result
bad = result.failures + result.errors
lines = ["## Host tests (Python and native, Linux)", "",
         "- **%d tests, %d failed, %d skipped**" % (result.testsRun, len(bad), len(result.skipped))]
if bad:
    lines += ["", "Failed:", ""] + ["- `%s`: %s" % (t.id(), e.strip().splitlines()[-1][:300]) for t, e in bad]
if result.skipped:
    lines += ["", "Skipped, by name:", ""] + ["- `%s`: %s" % (t.id(), why) for t, why in result.skipped]
text = "\n".join(lines) + "\n"
print(text)
if os.environ.get("GITHUB_STEP_SUMMARY"):
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
        f.write(text)
for t, e in bad:
    print("::error title=%s::%s" % (t.id(), e.strip().splitlines()[-1][:300]))
sys.exit(0 if result.wasSuccessful() and result.testsRun else 1)
