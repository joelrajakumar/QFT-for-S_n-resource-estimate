import pytest

from snqft.provenance import read_record, write_record


def test_validation_evidence_identifies_its_run(tmp_path):
    path = tmp_path / 'check.json'
    write_record(path, [5], 'example', {'bits': 17})
    result, stamp = read_record(path, 'example')
    assert result == [5]
    assert stamp['parameters'] == {'bits': 17}
    with pytest.raises(ValueError, match='incompatible'):
        read_record(path, 'different_producer')
    path.write_text('[4]')
    with pytest.raises(ValueError, match='incompatible'):
        read_record(path, 'example')


def test_unversioned_records_need_regeneration(tmp_path):
    path = tmp_path / 'old.json'
    path.write_text('[]')
    with pytest.raises(ValueError, match='no provenance'):
        read_record(path, 'example')
