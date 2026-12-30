#!/bin/bash
set -eu
dest=$PWD/${1:-evidence/replay}
mkdir -p "$dest"
for spec in ${SPECS:-phase01_recurrent:symbolic phase02_extraction:eval phase03_projection:evaluate phase04_nonlinear:audit phase05_dynamic_routing:test pilot_digits:dense}; do
 d=${spec%:*}
 tmp=$(mktemp -d)
 cp experiments/$d/*.{pt,py} "$tmp" 2>/dev/null || cp experiments/$d/*.py "$tmp"
 mkdir "$dest/$d"
 (cd "$tmp"; python -u "${spec#*:}.py") > "$dest/$d/run.log" 2>&1 || echo failed >> "$dest/$d/run.log"
 find "$tmp" -name '*.csv' -exec cp {} "$dest/$d/" \;
 for file in "$dest/$d"/*.csv; do if test -f "$file"; then sed -i 's/\r$//' "$file"; fi; done
done
