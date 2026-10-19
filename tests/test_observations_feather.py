import json
from pathlib import Path

import numpy as np
import pytest
from pyarrow import feather
from pydantic import ValidationError

from psrspin.observations.data import SpinPulsar
from psrspin.observations.enterprise import export_pint_feather
from psrspin.observations.feather import FeatherMetadata
from psrspin.observations.pint import load_spin_pulsar_from_pint

PINT_DATA = Path(__file__).parent / "data" / "pint"


@pytest.fixture
def metadata_payload():
    return {
        "schema_version": 1,
        "timing_engine": "pint",
        "time_origin_mjd": "58000.12345678901234567890",
        "omega_ref_rad_s": 1000.0,
        "timing_design_units": None,
    }


@pytest.mark.parametrize("timing_design_units", [None, []])
def test_metadata_preserves_origin_text_and_unit_availability(
    metadata_payload, timing_design_units
):
    metadata_payload["timing_design_units"] = timing_design_units

    metadata = FeatherMetadata.model_validate_json(
        json.dumps(metadata_payload).encode("utf-8")
    )

    assert metadata.time_origin_mjd == metadata_payload["time_origin_mjd"]
    assert metadata.timing_design_units == timing_design_units


@pytest.mark.parametrize("origin", ["NaN", "Infinity", "-Infinity"])
def test_metadata_rejects_nonfinite_origin(metadata_payload, origin):
    metadata_payload["time_origin_mjd"] = origin

    with pytest.raises(ValidationError, match="time_origin_mjd"):
        FeatherMetadata.model_validate_json(
            json.dumps(metadata_payload).encode("utf-8")
        )


def test_metadata_requires_schema_version(metadata_payload):
    del metadata_payload["schema_version"]

    with pytest.raises(ValidationError, match="schema_version"):
        FeatherMetadata.model_validate_json(
            json.dumps(metadata_payload).encode("utf-8")
        )


@pytest.mark.parametrize("version", [True, 1.0, 2])
def test_metadata_requires_supported_integer_version(metadata_payload, version):
    metadata_payload["schema_version"] = version

    with pytest.raises(ValidationError, match="schema_version"):
        FeatherMetadata.model_validate_json(
            json.dumps(metadata_payload).encode("utf-8")
        )


def test_pint_feather_round_trip(tmp_path):
    parfile = PINT_DATA / "binary_bt.par"
    timfile = tmp_path / "flags.tim"
    # Keep the fixture's unsorted rows and zero proper motion. Missing flags
    # must remain distinct from the literal string "None" after sorting.
    lines = (PINT_DATA / "binary_bt.tim").read_text().splitlines()
    for row, flags in enumerate(
        (" -f A -tag None", " -f A", " -f B -tag KeepCase"), start=1
    ):
        lines[row] += flags
    timfile.write_text("\n".join(lines) + "\n")
    output = tmp_path / "pulsar.feather"

    restored = SpinPulsar.from_partim(
        parfile,
        timfile,
        timing_engine="pint",
        feather_path=output,
        allow_reduced_precision=True,
    )
    direct = load_spin_pulsar_from_pint(
        parfile, timfile, allow_reduced_precision=True
    )

    np.testing.assert_array_equal(restored.state_time_s, direct.state_time_s)
    for name in ("residuals", "toaerrs", "Mmat"):
        np.testing.assert_array_equal(
            getattr(restored.pulsar, name), getattr(direct.pulsar, name)
        )
    assert restored.pulsar.fitpars == direct.pulsar.fitpars == ("A1",)
    assert restored.timing_design_units == direct.timing_design_units
    assert restored.omega_ref_rad_s == direct.omega_ref_rad_s
    assert restored.pulsar.flags.keys() == direct.pulsar.flags.keys()
    for name in direct.pulsar.flags:
        np.testing.assert_array_equal(
            restored.pulsar.flags[name], direct.pulsar.flags[name]
        )
    np.testing.assert_array_equal(
        restored.pulsar.flags["tag"], [None, "KeepCase", "None"]
    )
    view = restored.to_discovery_measurement_view(selection_flag="f")
    np.testing.assert_array_equal(view.backend_flags, ["A", "B", "A"])
    assert restored.pulsar.pos_t.shape == (restored.n_rows, 3)
    np.testing.assert_array_equal(
        restored.pulsar.pos_t,
        np.broadcast_to(restored.pulsar.pos_t[0], (restored.n_rows, 3)),
    )

    table = feather.read_table(output)
    metadata = FeatherMetadata.model_validate_json(table.schema.metadata[b"psrspin"])
    # The file keeps the full timing design; SpinPulsar owns dropping columns.
    assert json.loads(table.schema.metadata[b"json"])["fitpars"] == [
        "Offset", "F0", "F1", "A1"
    ]
    assert metadata.timing_design_units[0] == "dimensionless"
    assert len(metadata.timing_design_units) == 4
    assert table["flags_tag"].to_pylist() == [None, "KeepCase", "None"]
    assert table["backend_flags"].to_pylist() == ["A", "B", "A"]


def test_pint_feather_failure_preserves_existing_output(tmp_path, monkeypatch):
    output = tmp_path / "pulsar.feather"
    original = b"existing output must survive"
    output.write_bytes(original)
    paths_before_export = set(tmp_path.iterdir())

    def fail_augmentation(path, state_time_s, metadata):
        path.write_bytes(b"incomplete augmentation")
        raise OSError("injected augmentation failure")

    monkeypatch.setattr(
        "psrspin.observations.enterprise.augment_enterprise_feather",
        fail_augmentation,
    )

    with pytest.raises(OSError, match="injected augmentation failure"):
        export_pint_feather(
            PINT_DATA / "binary_bt.par",
            PINT_DATA / "binary_bt.tim",
            output,
            allow_reduced_precision=True,
        )

    assert output.read_bytes() == original
    assert set(tmp_path.iterdir()) == paths_before_export
