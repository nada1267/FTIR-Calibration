import numpy as np
import pandas as pd
import pytest
from ftir_project.pipeline import MSC_SG, SPEC


def test_msc_sg_preserves_shape_and_finite_values():
    rng=np.random.default_rng(7)
    X=rng.normal(size=(8,257))
    transformed=MSC_SG().fit(X).transform(X)
    assert transformed.shape==X.shape
    assert np.isfinite(transformed).all()


def test_spectrum_column_count():
    assert len(SPEC)==257
    assert SPEC[0]=='wn_1' and SPEC[-1]=='wn_257'
