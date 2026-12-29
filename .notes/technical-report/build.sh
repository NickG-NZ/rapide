#!/bin/sh
# Build the report by default, or use ./build.sh literature-review for the review.
# Both use pandoc and tectonic.
set -e
cd "$(dirname "$0")"
target=${1:-rapide}
case "$target" in
  rapide) author="Nick Goodson"; size=10pt ;;
  literature-review) author="Rapide"; size=11pt ;;
  *) echo "Usage: $0 [rapide|literature-review]" >&2; exit 2 ;;
esac
pandoc "$target.md" -f gfm+tex_math_dollars -o "$target.pdf" \
  --pdf-engine=tectonic --lua-filter=report.lua -H report.tex \
  -V documentclass=article -V papersize=a4 -V fontsize="$size" \
  -V geometry:margin=22mm -V geometry:top=24mm -V geometry:bottom=24mm \
  -V colorlinks=true -V linkcolor=black -V urlcolor=rapide -V filecolor=rapide \
  -V author-meta="$author"
