![NW-flex logo](nwflex_logo.svg)
# NW-flex


**Flexible alignment for complicated references**

NW-flex is a sequence alignment library designed for short
tandem repeats (STRs) and other complex regions. 

The algorithm extends classical Needleman-Wunsch/Gotoh alignment by
introducing a contraction operation. 
Where semi-global alignment permits
unpenalized overhangs at sequence ends, NW-flex extends this
behavior to designated internal blocks. 

Given an STR locus model that spans a range of repeat counts, 
NW-flex aligns reads without assuming a fixed number of repeats,
finding an optimal alignment over all candidate repeat lengths
in a single pass.

> **Paper:** [Flexible-block sequence alignment for short tandem repeats](https://doi.org/10.1093/nargab/lqag141) — *NAR Genomics and Bioinformatics* (2026)

## Key Features

- **Provably optimal alignments**: finds the best-scoring alignment over all
allowed contractions (no heuristics.)
- **Preset workflows**: ready-to-use entry points for common flex models:
    - Single-block contraction
    - STR phase-aware alignment
    - Multi-block/compound loci
- **Standard alignment modes**: global and semi-global variants supported.
- **Visualization tools**: plots and inspectors for alignments, DP state, and contractions.
- **Optional Cython acceleration**: a drop-in fast core for performance-critical use cases.
- **Educational notebooks**: derivations and interactive experiments.
- **Resolves the variation standard aligners miss**: at repeat loci the dominant variation is a change in repeat copy number, which general-purpose short-read aligners (e.g. BWA-MEM) systematically misresolve; NW-flex recovers it by construction — see [Resolving repeat-count variation](#resolving-repeat-count-variation).    


## Installation
**Requires Python 3.11 or later.**
```bash
# Create and activate conda environment
conda create --name nwflex python=3.11
conda activate nwflex

# Clone and install
git clone https://github.com/nwflex/nwflex.git
cd nwflex
pip install -e .
```

The installation will also compile the Cython extension automatically, which requires a C compiler (e.g. `gcc`, `clang`, or `MSVC`).
The only default python dependency is `numpy`.
For additional functionality, see use the [Optional Dependencies](#optional-dependencies) described below.

## "Hello World."
```python
from nwflex import default, align_standard, align_single_block

scoring_params = default.scoring_params()
nw_result  = align_standard    ("ACGT", "AGT",       **scoring_params)
nwf_result = align_single_block("ACGT", "AGT", 1, 4, **scoring_params)

print("Standard NW:")
print(f"Score: {nw_result.score}")   # -5.0
print(f"X_aln: {nw_result.X_aln}")   # ACGT
print(f"Y_aln: {nw_result.Y_aln}")   # A-GT

print("\nSingle-block NW-flex:")
print(f"Score: {nwf_result.score}")   # 15.0
print(f"X_aln: {nwf_result.X_aln}")   # AGT
print(f"Y_aln: {nwf_result.Y_aln}")   # AGT
print(f"Jumps: {nwf_result.jumps}")   # [RowJump(from_row=1, to_row=3, col=2, state=1)]
```
**Expected output:**
```
Standard NW:
Score: -5.0
X_aln: ACGT
Y_aln: A-GT

Single-block NW-flex:
Score: 15.0
X_aln: AGT
Y_aln: AGT
Jumps: [RowJump(from_row=1, to_row=3, col=2, state=1)]
```

## Common workflows

### Aligning reads to an STR locus
The most common use case is aligning reads to a reference sequence
that contains a short tandem repeat (STR) region. We assume the region has a left flank `A`, repeat region `Z`, and right flank `B`, so that the full reference is `X = A · Z · B`.
The repeat region `Z` consists of `N` copies of a motif `R`, i.e. `Z = R^N` where we choose `N` to be large enough to cover all expected repeat counts in reads.

```python
import nwflex as nw

# 1. Define the STR locus structure
locus = nw.STRLocus(
    A="ATCGATCG", # Left flank (8 bp)
    R="CAG",      # Repeat motif (3 bp)
    N=10,         # Reference repeat count (extra-roomy)
    B="GTCAGTCA", # Right flank (8 bp)
)
# 2. Use default scoring model (match=5.0) for semiglobal alignment
scoring_params = nw.default.scoring_params(semiglobal=True)

# 3. Create a simulated read with fewer repeats.
#    In this case, 3 complete repeats.
Y = locus.build_locus_variant(a=0, b=0, M=3)  

# 4. Align the read using STR-aware NW-flex
result = nw.align_STR_block(
    strLocus=locus,
    Y=Y,
    **scoring_params
)

# Alignment against best reference X*
print("\nContracted alignment")
print(result.X_aln, result.Y_aln, sep="\n")

# Full alignment to the reference X
# i.e. jumps as gaps
X_full, Y_full = result.expanded_alignment(locus.X, Y)
a, b, M = locus.jumps_to_phase(result.jumps)

print("\nExpanded alignment")
print(X_full, Y_full, sep="\n")
print(f"\nAligned to repeat phase: (a={a}, b={b}, M={M})")
print(f"Alignment score        : {result.score}")
print(f"Perfect alignment      : {len(Y)*5.0}")
```
**Expected output**
```
Contracted alignment
ATCGATCGCAGCAGCAGGTCAGTCA
ATCGATCGCAGCAGCAGGTCAGTCA

Expanded alignment
ATCGATCGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGGTCAGTCA
ATCGATCG---------------------CAGCAGCAGGTCAGTCA

Aligned to repeat phase: (a=0, b=0, M=3)
Alignment score        : 125.0
Perfect alignment      : 125.0
```

### Batch alignment with RefAligner

For aligning many reads against the same reference (e.g. in a pipeline),
`RefAligner` caches the reference encoding and reuses pre-allocated DP
buffers across reads. This is the fastest path for production use.

```python
import nwflex as nw

# Define locus and scoring
locus = nw.STRLocus(A="ATCGATCG", R="CAG", N=10, B="GTCAGTCA")
scoring = nw.default.align_params(semiglobal=True)
ep = nw.build_EP_STR_phase(locus.n, locus.s, locus.e, locus.k)

# Create aligner (caches reference data and DP buffers)
aligner = nw.RefAligner(
    ref=locus.X,
    extra_predecessors=ep,
    **scoring,
)

# Align individual reads
result = aligner.align_simple("ATCGATCGCAGCAGCAGGTCAGTCA")
print(result)
# {'score': 125.0, 'aligned_bases': 25, 'start_pos': 1, 'cigar': '8M21N17M'}

# Or batch-align
reads = [locus.build_locus_variant(0, 0, M) for M in range(1, 6)]
for res in aligner.align_batch_simple(reads):
    print(f"score={res['score']:.0f}  cigar={res['cigar']}")
```

`align_simple` returns a dict with `score`, `start_pos`, `cigar`, and
`aligned_bases`. For the full `AlignmentResult` (aligned strings, path,
jumps), use `aligner.align(read)` instead.

### Cython acceleration

The Cython extension compiles automatically during `pip install -e .`
and provides a unified DP kernel that handles fill, traceback, and CIGAR
generation in a single C-speed call. The Python API (`align_standard`,
`align_single_block`, `RefAligner`, etc.) uses it transparently when
available. If the extension fails to compile (missing C compiler), the
library falls back to the pure-Python DP core with identical results.

To check availability:
```python
from nwflex.fast import CYTHON_AVAILABLE
print(CYTHON_AVAILABLE)  # True if compiled
```

### Resolving repeat-count variation

At an STR locus, the most common form of variation is a change in the
number of repeat copies. General-purpose short-read aligners handle this
poorly: when a read's repeat count differs from the reference, a local
aligner can score better by clipping at the repeat boundary than by
spanning the repeat-length indel. NW-flex enumerates repeat-copy changes
explicitly, so it recovers the correct repeat length by construction.

Notebooks [`07`](notebooks/07_NWflex_BWA_Comparison.ipynb) and
[`08`](notebooks/08_NWflex_Compound.ipynb) benchmark NW-flex against
**BWA-MEM** on 150 bp reads simulated from real human STR loci (hg38).
Every alignment is rescored under a common global (Needleman-Wunsch)
scheme and counts as correct only if it recovers the true repeat length.

![Single-repeat correctness vs repeat-count difference](docs/images/A__delta.png)

*Single-repeat correct-length rate as the haplotype's count departs from
the reference by Δ. NW-flex stays at 100% across the sweep; BWA-MEM
degrades with |Δ| — sharply at default parameters, and still imperfect
with soft-clipping suppressed, especially for contractions (Δ < 0).*

The gap is starkest for **compound** repeats — two adjacent motifs whose
counts vary independently:

![Compound-repeat correctness across the (Δ₁, Δ₂) grid](docs/images/perf_heatmap_compound.png)

*Correctness over the (Δ₁, Δ₂) grid; each cell is split (square = forward
strand, circle = reverse complement). NW-flex (right) is correct across
the grid; BWA-MEM (left, center) only near Δ = 0.*

On the manuscript's locus panel, BWA-MEM at default parameters recovers
the correct repeat length for 69–75% of single-repeat reads at the
largest differences tested (|Δ| = 5), dropping to 21% for compound reads
at the shortest bridge, while NW-flex stays at 100% throughout. Full
methodology and per-test results are in the notebooks and the
[preprint](https://doi.org/10.64898/2025.12.22.695990).

### Reproducing performance figures

The performance figures are regenerated from the simulation pipeline
(needs `bwa` and `samtools` on `PATH`):

```bash
# 1. Run the parametric sweeps
python scripts/run_batch_sweep.py --config scripts/configs/single_repeat.yaml
python scripts/run_batch_sweep.py --config scripts/configs/compound.yaml

# 2. Aggregate across loci
python scripts/aggregate_results.py         --config scripts/configs/single_repeat.yaml
python scripts/aggregate_per_locus_for_A.py --config scripts/configs/single_repeat.yaml

# 3. Render the figures (default subset; --all-extras for exploratory variants)
python scripts/build_manuscript_figures.py
```

### Optional Dependencies

```bash
# For plotting (matplotlib, seaborn)
pip install -e .[plot]

# For development/testing
pip install -e .[dev]

# For running notebooks
pip install -e .[notebooks]

# Everything
pip install -e .[all]
```

> **Notebooks 07–08** additionally require `bwa` and `samtools` on your `PATH`
> — they shell out to BWA-MEM for the NW-flex vs BWA-MEM comparison. Install
> them with your system package manager, e.g. `conda install -c bioconda bwa
> samtools`. If either is missing, the BWA cells skip cleanly with an
> installation hint; the rest of each notebook still runs.

## Terminology

**NW-flex** uses the following notation throughout the codebase and documentation, reflecting the formalism in the preprint:

### Reference Model: X = A · Z · B

| Symbol | Meaning | Example |
|--------|---------|---------|
| **X** | Full reference sequence            | `"ACGTATATGCTAC"` |
| **A** | Left flank (fixed prefix)          | `"ACGT"` |
| **Z** | Flexible interior block            | `"ATAT"` |
| **B** | Right flank (fixed suffix)         | `"GCTAC"` |
| **s** | Start index of Z in X (= len(A))   | `4` |
| **e** | End index of Z in X (= s + len(Z)) | `8` |

### STR Model: Z = R^N

| Symbol | Meaning | Example |
|--------|---------|---------|
| **R** | Repeat motif (unit sequence) | `"AT"` |
| **N** | Number of repeats in reference | `4` (so Z = "ATATATAT") |
| **k** | Motif length (= len(R)) | `2` |
| **M** | Number of repeats in read variant | `2` (so Z* = "ATAT") |

### Alignment

| Symbol | Meaning |
|--------|---------|
| **Y** | Read sequence to align against X |
| **Z*** | Contracted version of Z in alignment |
| **Jump** | A skip over part of Z during alignment |
| **EP** | Extra predecessors, E(i) is the set of allowed jumps to row i |

## Documentation

### Supplementary Notebooks
The `notebooks/` directory contains a pedagogical series explaining NW-flex from first principles:

| Notebook | Description |
|----------|-------------|
| `01_Alignment_Basics.ipynb` | Introduction to pairwise alignment and DAG representation |
| `02_NWflex_Core.ipynb` | The Extra Predecessor framework and core algorithm |
| `03_NWflex_Validation.ipynb` | Correctness validation against baseline implementations |
| `04_NWflex_STR.ipynb` | Application to Short Tandem Repeat alignment |
| `05_NWflex_Cython.ipynb` | Cython acceleration and performance |
| `06_NWflex_STR_locus.ipynb` | Simulating reads from STR loci and phase-aware alignment |
| `07_NWflex_BWA_Comparison.ipynb` | NW-flex vs BWA-MEM on simulated reads from real STR loci: length sweep and single-SNV comparison |
| `08_NWflex_Compound.ipynb` | NW-flex vs BWA-MEM on compound-repeat loci: $(\Delta_1, \Delta_2)$ sweep with a bridge of length $\lvert M \rvert$ |
| `Appendix_TRF.ipynb` | TRF panel construction: parsing, isolation/purity filtering, and reproduction of `data/hg38_motif_sample_K100.tsv` |

A merged PDF can be generated with the command 
```bash
cd notebooks && ./build_pdf.sh
```

### Module Reference

| Module | Purpose |
|--------|---------|
| `aligners.py` | User-facing alignment functions and `RefAligner`:<br> `align_standard`, `align_single_block`, `align_STR_block`, `RefAligner` |
| `dp_core.py` | Core alignment dataclasses:<br>`FlexInput`, `FlexData`, `RowJump`, `AlignmentResult` |
| `ep_patterns.py` | EP configuration builders:<br> `build_EP_standard`, `build_EP_single_block`, `build_EP_STR_phase`, `build_EP_multi_STR` |
| `fast.py` | Cython wrapper:<br> `run_flex_dp_fast()`, `DPBuffers` |
| `repeats.py` | STR utilities:<br> `phase_repeat`, `STRLocus`, `CompoundSTRLocus` |
| `validation.py` | Baseline implementations for testing:<br> `nwg_global`, `sflex_naive` |
| `simulation/` | Simulation harness for the NW-flex vs BWA-MEM performance comparison.<br>`simulation.core` — locus/haplotype construction, read tiling, BWA-MEM and NW-flex wrappers, CIGAR decoding, per-arm correctness, mirror-frame strand handling, scoring helpers.<br>`simulation.viz` — ASCII and matplotlib alignment visualizations.<br>`simulation.sweep` — parametric sweep harness with method classes for BWA-MEM and NW-flex (single and compound repeats). |

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=nwflex --cov-report=term-missing
```

See `tests/README.md` for detailed test documentation.

## Algorithm Overview

NW-flex modifies the standard Gotoh three-state recurrence by allowing additional predecessor rows beyond the baseline `i-1`:

```
Standard:  M[i,j] depends on M[i-1, j-1], Xg[i-1, j-1], Yg[i-1, j-1]
NW-flex:   M[i,j] depends on {i-1} ∪ E(i) predecessor rows
```

Where `E(i)` is the **extra predecessor set** for row `i`. This enables:

- **Single-block flex**: Skip over a designated block region
- **STR phase alignment**: Skip repeat units while maintaining phase consistency
- **Multi-STR**: Handle compound loci with multiple repeat blocks

The traceback records which predecessor was used, allowing reconstruction of the alignment path including any "jumps" over repeat regions.

## Project Structure

```
nwflex/
├── nwflex/            # Package source
│   ├── aligners.py    # User-facing API
│   ├── dp_core.py     # Core DP algorithm
│   ├── ep_patterns.py # EP configuration builders
│   ├── fast.py        # Cython interface
│   ├── repeats.py     # STR utilities
│   ├── plot/          # Visualization subpackage
│   ├── simulation/    # NW-flex vs BWA-MEM simulation harness
│   └── _cython/       # Cython source
├── notebooks/         # Educational + manuscript notebooks
├── scripts/           # Sweep coordinator, aggregators, manuscript-figure builder
├── supplement/        # Generated sweep outputs and figures (gitignored; not tracked)
├── docs/images/       # README figures
└── tests/             # pytest test suite
```

## Citation

If you use NW-flex in your research, please cite:

> Yu, Z. and Levy, D. (2026).
> [Flexible-block sequence alignment for short tandem repeats](https://doi.org/10.1093/nargab/lqag141).
> *NAR Genomics and Bioinformatics*, **8**(4), lqag141.
> https://doi.org/10.1093/nargab/lqag141

## License

MIT License. See [LICENSE](LICENSE) for details.
