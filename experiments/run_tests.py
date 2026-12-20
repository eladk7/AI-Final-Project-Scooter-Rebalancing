import subprocess
import sys
from pathlib import Path

command = [
    sys.executable,
    "-u",
    "-m",
    "unittest",
    "discover",
    "-s",
    "tests",
    "-v",
]

process = subprocess.Popen(
    command,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    encoding="utf-8",
    errors="replace",
    bufsize=1,
)

with Path("results/final_tests.txt").open(
    "w", encoding="utf-8"
) as log:
    for line in process.stdout:
        print(line, end="", flush=True)
        log.write(line)
        log.flush()

sys.exit(process.wait())
