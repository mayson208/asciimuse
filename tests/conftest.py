"""For all tests: what they open is written down in a folder of their own, not in the home folder."""
import os
import tempfile

os.environ["ASCIIMUSE_HOME"] = tempfile.mkdtemp(prefix="asciimuse-tests-")
