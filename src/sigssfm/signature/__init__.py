"""Signature tools.

strat.py         Stratonovich words of one map step, Chen's rule, Legendre coefficients, areas (this project)
words.py         word sets, prefix closure, Signax layout                       } carried over unchanged from
ito_basis.py     exact Ito inner products and the orthogonal signature basis    } the FK-PINN code
ito_features.py  Ito signature features, Signax and sparse backends             }
"""

from sigssfm.signature.ito_basis import E_prod, norm2, orthogonal_basis
from sigssfm.signature.ito_features import ito_signature, stratonovich_signature, time_augmented_increments
from sigssfm.signature.words import WordTables, dense_index, feature_words, word_tables

__all__ = [
    "E_prod",
    "norm2",
    "orthogonal_basis",
    "ito_signature",
    "stratonovich_signature",
    "time_augmented_increments",
    "WordTables",
    "dense_index",
    "feature_words",
    "word_tables",
]
