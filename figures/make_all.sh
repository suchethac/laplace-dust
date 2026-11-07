#!/bin/sh
# Recompute the figures that need only this package (1-4, 12, 14; about a minute, mostly the Monte Carlo of 14) and
# draw all 14 manuscript figures from the shipped data into figures/output/.  Run from anywhere.
set -e
cd "$(dirname "$0")"
for p in prep_01_schematic prep_02_laplace prep_03_grains prep_04_params prep_12_ptau prep_14_scatter; do
  echo "== $p"; python3 "$p.py"
done
for p in plot_*.py; do
  echo "== $p"; python3 "$p"
done
echo "figures are in $(pwd)/output; recomputed data in output/data (compare with laplace_dust/data/figdata)"
