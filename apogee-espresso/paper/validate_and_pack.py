"""Validate AASTeX manuscript integrity (citations, refs, figures, abstract length, environments) and build Overleaf zip."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent
tex = (root / "main.tex").read_text()
bib = (root / "references.bib").read_text()

# 1. Abstract word count (AAS limit <= 250)
m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
assert m_abs is not None, "Missing abstract!"
abs_txt = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", m_abs.group(1))
abs_words = len(abs_txt.split())
print(f"Abstract words: {abs_words} (AAS limit <= 250)")

# 2. Citations vs BibTeX
bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
cite_keys: set[str] = set()
for grp in re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex):
    for k in grp.split(","):
        cite_keys.add(k.strip())
missing_cites = cite_keys - bib_keys
unused_bib = bib_keys - cite_keys
print(f"Citations: {len(cite_keys)} unique | Missing in .bib: {missing_cites} | Unused in .bib: {unused_bib}")

# 3. Labels vs Refs
labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
print(f"Labels: {len(labels)} | Refs: {len(refs)} | Missing labels: {refs - labels}")

# 4. Graphics files
figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
missing_figs = [f for f in figs if not (root / f).exists()]
print(f"Figures: {len(figs)} | Missing files: {missing_figs}")

# 5. Environment balance
begins = re.findall(r"\\begin\{([^}]+)\}", tex)
ends = re.findall(r"\\end\{([^}]+)\}", tex)
print(f"Environments: begins={len(begins)}, ends={len(ends)}, balanced={sorted(begins) == sorted(ends)}")

# 6. Stray markdown backticks
raw_bt = tex.count("`")
print(f"Stray backticks in main.tex: {raw_bt}")

# 7. Package Overleaf-ready zip bundle
zp = root / "apogee_nir_aj_overleaf.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(root / "main.tex", "main.tex")
    zf.write(root / "references.bib", "references.bib")
    for f in figs:
        zf.write(root / f, f)
print(f"Packaged Overleaf bundle: {zp} ({zp.stat().st_size / 1e6:.2f} MB)")
