import numpy as np

from trilens.data.snp_matrix_from_vcf import genotype_column, genotype_column_and_missing


def genotypes():
    return [[0, 0, True], [1, 1, True], [-1, -1, False], None, [2, 2, True]]


def test_the_folded_column_is_unchanged():
    col = genotype_column(genotypes(), range(5))
    assert col.tolist() == [0, 1, 0, 0, 2]
    assert col.dtype == np.int8


def test_absent_calls_are_reported_apart_from_reference_calls():
    col, missing = genotype_column_and_missing(genotypes(), range(5))
    assert col.tolist() == [0, 1, 0, 0, 2]
    assert missing.tolist() == [False, False, True, True, False]


def test_writing_a_distinct_value_leaves_the_called_cells_alone():
    col, missing = genotype_column_and_missing(genotypes(), range(5))
    written = np.where(missing, np.int8(-1), col).astype(np.int8)
    assert written.tolist() == [0, 1, -1, -1, 2]
    assert written[~missing].tolist() == col[~missing].tolist()
