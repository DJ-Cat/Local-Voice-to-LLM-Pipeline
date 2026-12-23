import os
import tempfile

# keep test state (pending actions, CLI workdir) out of ~/.cache
os.environ["TALK_STATE_DIR"] = tempfile.mkdtemp(prefix="talk-test-")
