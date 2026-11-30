#!/bin/sh
# Recompute the figure data that need only this package (Figures 1, 2, 16 and 17; about a minute, mostly the Monte Carlo
# of Figure 16) into figures/output/data/, then draw all 20 figures of the paper (22 PDFs) from the shipped data into
# figures/output/.  Run from anywhere.
set -e
cd "$(dirname "$0")"
for p in prep_01_galaxy_age prep_02_laplace prep_16_scatter prep_17_effext; do
  echo "== $p"; python3 "$p.py"
done
for p in plot_[0-9][0-9]_*.py; do
  echo "== $p"; python3 "$p"
done
echo "figures are in $(pwd)/output; recomputed data in output/data (compare with laplace_dust/data/figdata)"
