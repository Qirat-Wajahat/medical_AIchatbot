"""Test package. Photos a test loads are fake, so they go to a folder of their own, never to instance/."""
import atexit
import os
import shutil
import tempfile

os.environ["ANNA_PHOTO_CACHE"] = tempfile.mkdtemp(prefix="anna-test-photos-")
atexit.register(shutil.rmtree, os.environ["ANNA_PHOTO_CACHE"], ignore_errors=True)
