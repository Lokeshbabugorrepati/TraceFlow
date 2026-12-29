"""Cross-platform environment check:  python scripts/preflight.py
Verifies Python version, pinned package versions, required files and .env. Exit code 1 if anything is wrong."""
import importlib.metadata as md, os, re, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]; bad = []; ok = lambda m: print("  OK   ", m); no = lambda m: (print("  FAIL ", m), bad.append(m))
print(f"Python {sys.version.split()[0]} ({sys.platform})")
(ok if sys.version_info[:2] == (3, 12) else lambda m: print("  WARN ", m))("Python 3.12 is the tested version")
for line in (root / "requirements.lock.txt").read_text().splitlines():
    m = re.match(r"^([A-Za-z0-9_.\-]+)(\[.*\])?==(.+)$", line.strip())
    if not m: continue
    try: v = md.version(m.group(1)); (ok if v == m.group(3) else lambda x: print("  WARN ", x))(f"{m.group(1)} {v}" + ("" if v == m.group(3) else f" (tested with {m.group(3)})"))
    except md.PackageNotFoundError: no(f"{m.group(1)} not installed")
for f in ["config/payment_rails.yaml", "data/demo/accounts.csv.gz", "data/demo/txns.csv.gz", "data/demo/meta.json", "models/default/model.joblib", "models/default/pipeline.json"]:
    (ok if (root / f).exists() else no)(f if (root / f).exists() else f"missing {f} (run scripts/generate_dataset.py / scripts/train_model.py)")
(ok if (root / ".env").exists() else no)(".env present" if (root / ".env").exists() else "missing .env (copy .env.example to .env and set NEO4J_PASSWORD)")
sys.exit(1 if bad else 0)
