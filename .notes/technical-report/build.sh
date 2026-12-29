#!/bin/sh
# Build rapide.pdf from rapide.md. Needs pandoc and tectonic.
set -e
cd "$(dirname "$0")"
pandoc rapide.md -f gfm+tex_math_dollars -o rapide.pdf \
  --pdf-engine=tectonic --lua-filter=report.lua -H report.tex \
  -V documentclass=article -V papersize=a4 -V fontsize=10pt \
  -V geometry:margin=22mm -V geometry:top=24mm -V geometry:bottom=24mm \
  -V colorlinks=true -V linkcolor=black -V urlcolor=rapide -V filecolor=rapide \
  -V author-meta="Nick Goodson"
