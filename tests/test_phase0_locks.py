from rf_gemma.phase0_locks import load_locks, verify_locks


def test_locks_ok():
    errs = verify_locks(load_locks())
    assert errs == []
