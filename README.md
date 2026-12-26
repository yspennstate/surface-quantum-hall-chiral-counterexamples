# Counterexamples to universal surface quantum Hall predictions for chiral insulators

Yitzchak Shmalo

## Abstract

Prodan and Schulz-Baldes made predictions for the disordered surface of a three-dimensional chiral insulator: localization away from zero energy without a magnetic field, stable Hall states in every field, and a fixed size of the Hall step. They cannot hold for every gapped bulk and boundary, with localization tested by fractional moments of the resolvent. If planar reflection exchanges the two gradings in law, such a bound at one positive energy forces the two window Chern numbers to be -w/2 and w/2, where w is the bulk winding. So the bound fails when w is odd, and no window is stable when w is nonzero and even. At small perpendicular fields a triangular hopping pattern gives every pair of window Chern numbers with difference w, so the step magnitude can fail too. Generic disorder is left open.

Paper: [surface-quantum-hall-chiral-counterexamples.pdf](surface-quantum-hall-chiral-counterexamples.pdf)

DOI: [10.5281/zenodo.25651627](https://doi.org/10.5281/zenodo.25651627)

## Files

- `surface-quantum-hall-chiral-counterexamples.tex`, `surface-quantum-hall-chiral-counterexamples.pdf`: the paper
- `figures.py`: computes the data and draws the data figures (Python 3, NumPy, Matplotlib)
- `figures/`: the data files and figure files used by the paper
- `surface-quantum-hall-chiral-counterexamples.notation.json`: the symbol map for the table of notation

## Reproducing the figures

    python figures.py
    pdflatex surface-quantum-hall-chiral-counterexamples.tex
    pdflatex surface-quantum-hall-chiral-counterexamples.tex
    pdflatex surface-quantum-hall-chiral-counterexamples.tex
