import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness2 import __version__

files = []
for folder, pattern in [('harness2','*.py'),('harness2/prompts','*.txt'),('tools','*.py'),('tests','*.py')]:
    for path in sorted((ROOT/folder).rglob(pattern)):
        files.append({'path':str(path.relative_to(ROOT)), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
(ROOT/'SOURCE_MANIFEST.json').write_text(json.dumps({'version':__version__, 'files':files},indent=2)+'\n')
print(json.dumps({'frozen_source_files':len(files)}))
