"""Basic tracked-file and data-provenance checks, not a complete security audit."""
import subprocess,re,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
if (root/".git").exists():
    files=[root/n for n in subprocess.check_output(["git","ls-files","-z"],cwd=root).decode().split("\0") if n]
else: files=[p for p in root.rglob("*") if p.is_file()]
problems=[]
for p in files:
    if any(part in ("__pycache__",".pytest_cache",".git") for part in p.relative_to(root).parts): continue
    if p.name.startswith(".env") or p.suffix in (".pem",".key",".pkl",".joblib") or p.name=="secrets.toml": problems.append(str(p))
    if p.suffix in (".md",".py",".txt",".json",".yml") and p.name!="check_publication.py":
        s=p.read_text(errors="replace")
        if re.search(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",s) or "-----BEGIN PRIVATE KEY-----" in s: problems.append(str(p))
    if p.stat().st_size>2000000: problems.append(f"Oversize: {p}")
data=root/"data/ai4i2020.csv"
if hashlib.sha256(data.read_bytes()).hexdigest()!="dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e": problems.append("Data checksum mismatch")
if problems: raise SystemExit("\n".join(problems))
print("Publication scan and dataset checksum passed. Review rights and screenshots separately.")
