"""GAAC, GDPC, DPC, DDE and hybrid feature extraction."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from Bio import SeqIO

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
GROUPS = {
    "G1": "GAVLMI",
    "G2": "FYW",
    "G3": "KRH",
    "G4": "DE",
    "G5": "STCPNQ",
}
CODON_DEGENERACY = {
    "A": 4, "C": 2, "D": 2, "E": 2, "F": 2,
    "G": 4, "H": 2, "I": 3, "K": 2, "L": 6,
    "M": 1, "N": 2, "P": 4, "Q": 2, "R": 6,
    "S": 6, "T": 4, "V": 4, "W": 1, "Y": 2,
}
GROUP_NAMES = list(GROUPS)
DPC_PAIRS = [a + b for a in AMINO_ACIDS for b in AMINO_ACIDS]

def clean_sequence(sequence):
    """Validate and normalize a protein sequence."""
    seq = re.sub(r"\s+", "", str(sequence)).upper()
    invalid = sorted(set(seq) - set(AMINO_ACIDS))
    if invalid:
        raise ValueError(f"Unsupported amino-acid symbols: {invalid}")
    if len(seq) < 2:
        raise ValueError("Each sequence must contain at least two residues.")
    return seq

def extract_gaac(sequence):
    seq = clean_sequence(sequence)
    return np.asarray([
        sum(aa in GROUPS[group] for aa in seq) / len(seq)
        for group in GROUP_NAMES
    ], dtype=float)

def extract_gdpc(sequence):
    seq = clean_sequence(sequence)
    group_map = {aa: group for group, residues in GROUPS.items() for aa in residues}
    counts = {a + b: 0 for a in GROUP_NAMES for b in GROUP_NAMES}
    for a, b in zip(seq[:-1], seq[1:]):
        counts[group_map[a] + group_map[b]] += 1
    denom = len(seq) - 1
    return np.asarray([counts[key] / denom for key in counts], dtype=float)

def extract_dpc(sequence):
    seq = clean_sequence(sequence)
    counts = {pair: 0 for pair in DPC_PAIRS}
    for a, b in zip(seq[:-1], seq[1:]):
        counts[a + b] += 1
    denom = len(seq) - 1
    return np.asarray([counts[pair] / denom for pair in DPC_PAIRS], dtype=float)

def extract_dde(sequence):
    """Codon-degeneracy DDE variant; verify formula against target reference software."""
    seq = clean_sequence(sequence)
    observed = extract_dpc(seq)
    expected = np.asarray([
        (CODON_DEGENERACY[pair[0]] / 61.0) *
        (CODON_DEGENERACY[pair[1]] / 61.0)
        for pair in DPC_PAIRS
    ], dtype=float)
    variance = expected * (1.0 - expected) / (len(seq) - 1)
    return (observed - expected) / np.sqrt(np.maximum(variance, np.finfo(float).eps))

def extract_hybrid(sequence):
    """Return the 830-dimensional GAAC+GDPC+DPC+DDE vector."""
    vector = np.concatenate([
        extract_gaac(sequence),
        extract_gdpc(sequence),
        extract_dpc(sequence),
        extract_dde(sequence),
    ])
    if vector.shape != (830,):
        raise RuntimeError(f"Expected 830 features, got {vector.shape}")
    return vector

def load_fasta(fasta_path):
    path = Path(fasta_path)
    if not path.exists():
        raise FileNotFoundError(path)
    records = list(SeqIO.parse(str(path), "fasta"))
    if not records:
        raise ValueError("No FASTA records found.")
    identifiers, sequences = [], []
    for record in records:
        identifiers.append(record.id)
        sequences.append(clean_sequence(str(record.seq)))
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate FASTA identifiers detected.")
    return pd.DataFrame({"Protein_ID": identifiers, "Sequence": sequences})

def extract_feature_table(fasta_path, output_csv=None):
    proteins = load_fasta(fasta_path)
    matrix = np.vstack([extract_hybrid(seq) for seq in proteins["Sequence"]])
    names = (
        [f"GAAC_{i+1}" for i in range(5)] +
        [f"GDPC_{i+1}" for i in range(25)] +
        [f"DPC_{pair}" for pair in DPC_PAIRS] +
        [f"DDE_{pair}" for pair in DPC_PAIRS]
    )
    table = pd.DataFrame(matrix, columns=names)
    table.insert(0, "Length", proteins["Sequence"].str.len().values)
    table.insert(0, "Protein_ID", proteins["Protein_ID"].values)
    if output_csv is not None:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(output_csv, index=False)
    return table
