```bash
uv run --with beartype python - <<'PY'
from jaxtyping import install_import_hook

with install_import_hook(
    "psrspin.statespace",
    "beartype.beartype",
):
    import pytest

    raise SystemExit(pytest.main([
        "-q",
        "tests/test_kf_api.py",
        "tests/test_skf_innov_whitening.py",
        "tests/test_timing_models.py",
        "tests/test_two_component_numerics.py",
        "tests/test_one_component_strn.py",
        "-k",
        "not (prepared_kf_inputs_rejects_malformed_structure and replacement0)",
    ]))
PY
```