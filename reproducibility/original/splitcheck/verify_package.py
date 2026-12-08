"""Run from unpacked package; stdlib only."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
manifest=json.loads((root/'manifest_sha256.json').read_text())
errors=[]
for name,expected in manifest.items():
 p=root/name
 if not p.is_file():errors.append('Missing: '+name);continue
 if hashlib.sha256(p.read_bytes()).hexdigest()!=expected:errors.append('Mismatch: '+name)
print(f'Checked {len(manifest)} files; errors={len(errors)}')
for error in errors:print(error)
raise SystemExit(bool(errors))
