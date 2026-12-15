import subprocess
import sys


def test_gulec_import_is_lazy():
    subprocess.run([sys.executable, "-c",
        "import sys, ethosoftlib, ethosoftlib.gulec; "
        "assert ethosoftlib.providers.describe('model','gulec-encoder').name == 'gulec-encoder'; "
        "assert 'torch' not in sys.modules; assert 'nedotokenizer' not in sys.modules"],
        check=True)


def test_tokenizer_contract_rejects_unknown_schema():
    import pytest
    from ethosoftlib.gulec import tokenizer_contract
    class Wrong:
        def manifest(self):
            return {"schema": "old"}
    with pytest.raises(ValueError, match="schema"):
        tokenizer_contract(Wrong())
