#!/bin/sh
# Recompute the figure data that need only this package (Figures 01, 02, D1 and E1; about a minute, mostly the Monte Carlo
# of Figure D1) into figures/output/data/, then draw all 20 figures of the paper (20 PDFs) from the shipped data into
# figures/output/.  Run from anywhere.
set -e
cd "$(dirname "$0")"
for p in prep_01_galaxy_age prep_02_laplace prep_D1_scatter prep_E1_grains; do
  echo "== $p"; python3 "$p.py"
done
for p in plot_*.py; do
  echo "== $p"; python3 "$p"
done
echo "figures are in $(pwd)/output; recomputed data in output/data (compare with laplace_dust/data/figdata)"
