from timkf import pipeline as p


def test_pipeline_imports_without_optional_libstempo():
    # The package should import even when data-loader dependencies are missing.
    assert hasattr(p, "AnalysisRunner")
    assert hasattr(p, "create_prior_specs")
