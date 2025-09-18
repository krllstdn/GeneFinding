# Gene finding with Hidden Markov Models

This project implements a Hidden Markov Model (HMM) for identifying genes in *E. coli* genomic sequences. The model uses a specialized architecture designed to capture the structure of bacterial genes, including start codons, internal coding regions, and stop codons.

## Overview

The HMM-based gene finder uses a 42-state model to predict gene locations in DNA sequences. The model is trained on annotated *E. coli* sequences and can identify genes in new, unannotated sequences using the Viterbi algorithm.

## Model Architecture

The HMM consists of four main state groups plus start/end states:

- **Start State** (1): Silent initial state
- **Noncoding States** (4): Represent intergenic regions (one for each DNA base: A, T, G, C)
- **Start Codon States** (12): Represent the first 3 positions of genes (3 positions × 4 bases)
- **Internal Codon States** (12): Represent coding regions excluding start/stop codons (3 positions × 4 bases)
- **Stop Codon States** (12): Represent the last 3 positions of genes (3 positions × 4 bases)
- **End State** (1): Silent terminal state

### Transition Structure

The model implements specific transition patterns:
- **Within-group transitions**: Sequential progression through states in each group
- **Cross-group transitions**: 
  - Start → Noncoding states
  - Noncoding → Start codon states
  - Start codon → Internal codon states
  - Internal codon → Internal codon states (for gene extension)
  - Internal codon → Stop codon states
  - Start codon → Stop codon states (for short genes)
  - Stop codon → Noncoding states
  - Noncoding → End state

## Requirements

- Python 3.7+
- NumPy
- Standard library modules: `re`, `collections`

## Input Files

The program expects three input files in the current directory:

1. **`sequenceOfEcoliStrainM54.txt`**: Complete *E. coli* genome sequence
2. **`train.seqs`**: Training sequences with gene annotations
3. **`test.seqs`**: Test sequences for gene prediction

### File Formats

**Training/Test Sequence Format:**
```
<start> <end> [gene1_start,gene1_end] [gene2_start,gene2_end] ...
```

Example:
```
1	2800	 [190, 255] [337, 2799]
5021	5682	 [5234, 5530]
7960	9927	 [8238, 9191] [9306, 9893]
```

Where:
- `start`, `end`: Sequence coordinates in the genome (1-based indexing)
- `[gene_start,gene_end]`: Gene coordinates within the genome

## Usage

### Running the Gene Finder

```bash
python hmm_gene_finder.py
```

The program will:
1. Load the *E. coli* genome sequence
2. Parse training data and train the HMM
3. Load test sequences and make gene predictions
4. Output results to files
5. Display evaluation metrics

### Output Files

1. **`predictions.txt`**: Gene predictions in the same format as input files
2. **`accuracy.txt`**: Evaluation metrics (5 lines):
   - Number of predicted genes
   - Number of predicted genes overlapping with ground truth
   - Total length of predicted genes
   - Total length of overlapping regions
   - Jaccard index

## Algorithm Details

### Training

1. **State Assignment**: Each position in training sequences is assigned to the appropriate state based on gene annotations
2. **Transition Counting**: Transitions between consecutive states are counted with pseudocounts (value = 1)
3. **Probability Estimation**: Transition counts are normalized to probabilities

### Prediction

1. **Viterbi Algorithm**: Finds the most likely state sequence for test sequences
2. **Gene Identification**: Genes are identified by tracking transitions through start → internal → stop codon states
3. **Coordinate Reporting**: Gene boundaries are reported as start of first codon to end of last codon

## Evaluation Metrics

- **Overlap Count**: Number of predicted genes with any overlap with true genes
- **Length Metrics**: Total lengths of predicted genes and overlapping regions
- **Jaccard Index**: Similarity measure treating genes as sets of nucleotide positions

## Key Features

- **Biological Realism**: Model architecture reflects the structure of bacterial genes
- **Robust Training**: Uses pseudocounts to handle sparse data
- **Efficient Prediction**: Viterbi algorithm provides optimal state sequences
- **Comprehensive Evaluation**: Multiple metrics assess prediction quality

## Implementation Notes

- **Coordinate System**: Uses 1-based indexing to match biological conventions
- **Memory Efficiency**: Log probabilities prevent numerical underflow
- **Error Handling**: Robust parsing handles whitespace and formatting variations
- **Debugging Support**: Optional transition probability output for model verification

## Example Output

```
Loading E. coli sequence...
Loading training data...
Training HMM...
Sample transition probabilities:
START -> N1: 0.250000
N1 -> S1: 0.125000
S12 -> I1: 0.333333
I12 -> T1: 0.500000
T12 -> N1: 1.000000
Loading test data...
Making predictions...
Writing predictions...
Evaluating predictions...
Done!
Predicted 45 genes
Overlapping genes: 38
Jaccard index: 0.742156
```

## Limitations

- **Single Strand**: Only predicts genes on the given strand
- **Fixed Architecture**: State structure is optimized for typical bacterial genes
- **Training Dependency**: Performance depends on quality and quantity of training data

## Future Improvements

- Support for both DNA strands
- Dynamic model architecture adaptation
- Integration with other gene finding features (promoter regions, ribosome binding sites)
- Support for different bacterial species




### References
- [CTU's Bioinformatics course HW](https://cw.fel.cvut.cz/b242/courses/bin/assignments/hw4)
- [Mark Craven's biostatistics course task](https://www.biostat.wisc.edu/~craven/776/hw3.html)

