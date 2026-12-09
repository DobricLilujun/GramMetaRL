#!/bin/bash
# Verify-build the paper in /tmp with a body-length probe. Never touches the repo.
set -u
SRC=/raid/yewei/projects_yewei/GramMetaRL/paper
D=/tmp/texm
rm -rf "$D"; mkdir -p "$D/Figures"
cp "$SRC"/AnonymousSubmission2027.tex "$SRC"/sec_*.tex "$SRC"/grammetarl_refs.bib "$SRC"/aaai2027.bst "$D"/
cp "$SRC"/Figures/fig_*.pdf "$D"/Figures/
sed -e 's/^\\RequirePDFTeX$/% patched/' -e 's/^\\pdfpagewidth=8.5in$/\\paperwidth=8.5in/' \
    -e 's/^\\pdfpageheight=11in$/\\paperheight=11in/' "$SRC"/aaai2027.sty > "$D"/aaai2027.sty
export PATH=/raid/yewei/.venvs/gm-tex/bin:$PATH
cd "$D" || exit 1
/raid/yewei/.venvs/gm-lite/bin/python -c "
from pathlib import Path
p=Path('AnonymousSubmission2027.tex'); s=p.read_text()
p.write_text(s.replace('\\\\bibliography{grammetarl_refs}','\\\\typeout{FILLPROBE pagetotal=\\\\the\\\\pagetotal}\n\\\\label{endbody}\n\\\\clearpage\n\\\\bibliography{grammetarl_refs}'))"
timeout 900 /raid/yewei/.local/bin/tectonic --keep-logs --keep-intermediates AnonymousSubmission2027.tex > /tmp/v1.log 2>&1 || { echo "PASS1 FAILED"; tail -5 /tmp/v1.log; exit 1; }
bibtex AnonymousSubmission2027 > /tmp/vbib.log 2>&1 || { echo "BIBTEX FAILED"; tail -5 /tmp/vbib.log; exit 1; }
timeout 1700 /raid/yewei/.local/bin/tectonic --keep-logs --keep-intermediates --reruns 3 AnonymousSubmission2027.tex > /tmp/v2.log 2>&1 || { echo "PASS2 FAILED"; grep -E "^error|Error" /tmp/v2.log | head -5; exit 1; }
echo "bibitems: $(grep -c bibitem AnonymousSubmission2027.bbl)"
echo "body ends on page: $(grep -ao 'newlabel{endbody}{{}{[0-9]*}' AnonymousSubmission2027.aux | grep -o '[0-9]*')"
echo "last-page fill (pt, page goal ~538): $(grep -a FILLPROBE AnonymousSubmission2027.log | tail -1 | grep -o '[0-9.]*pt')"
echo "overfull: $(grep -acE 'Overfull' AnonymousSubmission2027.log)"
# Count only the failures that matter. A bare 'undefined' grep also catches the
# tectonic/XeTeX font-shape warning (TU/pcr/m/n) that the sed-patched style causes and
# that real pdfTeX does not have -- counting it here hides real breakage under noise.
echo "undefined refs/cites: $(grep -acE '(Reference|Citation) .* undefined' AnonymousSubmission2027.log)"
echo "(font-shape warnings ignored: $(grep -acE 'Font shape .* undefined' AnonymousSubmission2027.log))"
/raid/yewei/.venvs/gm-lite/bin/python -c "
import re,zlib
d=open('AnonymousSubmission2027.pdf','rb').read(); t=b''
for s in re.findall(rb'stream\r?\n(.*?)\r?\nendstream', d, re.S):
    try: t+=zlib.decompress(s)
    except Exception: pass
print('total pages (with clearpage probe):', re.findall(rb'/Count\s*([0-9]+)', t)[-1].decode())"
