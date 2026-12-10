import pytest

from snqft.verify_transform import check


@pytest.mark.parametrize('n', [2, 3, 4, 5])
def test_all_columns_with_computed_angles(n):
    result = check(n, eps=1e-3)
    assert result['recorded_error'] <= result['reuse_upper_bound'] + 1e-14
    assert result['reuse_upper_bound'] < 1e-3


def test_coarse_word_exposes_transform_error():
    assert check(5, bits=8)['recorded_error'] > 1e-3
