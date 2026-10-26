import importlib.util
from pathlib import Path

import numpy as np
import pytest

from psrspin.observations import SpinPulsar

SCRIPT = Path(__file__).parents[1] / "scripts" / "check_parkes_measurement_noise.py"
SPEC = importlib.util.spec_from_file_location("check_parkes_measurement_noise", SCRIPT)
diagnostic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnostic)


@pytest.fixture
def prepared_pulsar(monkeypatch):
    from discovery.pulsar import Pulsar

    pulsar = Pulsar()
    pulsar.name = "J0437-4715"
    pulsar.residuals = np.zeros(4)
    pulsar.toas = np.array([0.0, 0.1, 10.0, 10.1])
    pulsar.toaerrs = np.full(4, 1e-6)
    pulsar.freqs = np.full(4, 1400.0)
    pulsar.pos = np.array([1.0, 0.0, 0.0])
    pulsar.Mmat = np.ones((4, 1))
    pulsar.fitpars = ("A1",)
    pulsar.flags = {
        "B": np.array(["uwl_40CM", "uwl_20CM", None, "uwl_40CM"], dtype=object),
        "group": np.array(["UWL_sbA", "UWL_sbA", "None", "uwl_sba"], dtype=object),
        "pta": np.array(["PPTA", "", None, "None"], dtype=object),
    }
    psr = SpinPulsar(pulsar, pulsar.toas.copy(), 1000.0)
    # The real Feather reader owns loading and alignment; exercise matching on
    # its validated return type without requiring another native timing export.
    monkeypatch.setattr(
        SpinPulsar, "from_feather", classmethod(lambda cls, path: psr)
    )
    return psr


def test_inventory_preserves_each_declaration_and_source_tokens(
    tmp_path, capsys, prepared_pulsar
):
    parfile = tmp_path / "noise.par"
    source = (
        "# TNECORR -B ignored 9\n"
        "\n"
        "  TNECORR\t-B uwl_40CM 0.069762100\n"
        "TNECORR -B uwl_20CM 2.38633e-2\n"
        "TNECORR -group UWL_sbA 0.000587276\n"
        "TNECORR -B uwl_40CM 0.0100\n"
        "TNEQ -group UWL_sbA -7.06126\n"
    )
    parfile.write_text(source)

    assert diagnostic.main([str(parfile), str(tmp_path / "prepared.feather")]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "Pulsar: J0437-4715",
        "Prepared TOAs: 4",
        "line\tflag\tvalue\tdeclared_amplitude",
        "3\tB\tuwl_40CM\t0.069762100",
        "4\tB\tuwl_20CM\t2.38633e-2",
        "5\tgroup\tUWL_sbA\t0.000587276",
        "6\tB\tuwl_40CM\t0.0100",
        "Total TNECORR declarations: 4",
        "Declarations by flag: B=3, group=1",
        "Flag availability (null and empty values remain distinct):",
        "flag\tnull_rows\tempty_rows",
        "B\t1\t0",
        "group\t0\t0",
        "Selected TOAs per declaration:",
        "line\tselected_rows",
        "3\t2",
        "4\t1",
        "5\t2",
        "6\t2",
        "Declarations matched per TOA:",
        "matched_declarations\trows",
        "0\t1",
        "2\t2",
        "3\t1",
        "Nonzero pairwise selection overlaps (par-file line numbers):",
        "line_a\tline_b\tshared_rows",
        "3\t5\t1",
        "3\t6\t2",
        "4\t5\t1",
        "5\t6\t1",
    ]
    assert parfile.read_text() == source


@pytest.mark.parametrize(
    "declaration",
    [
        "TNECORR -B uwl_40CM",
        "TNECORR -B uwl_40CM 0.1 extra",
        "TNECORR B uwl_40CM 0.1",
        "TNECORR - uwl_40CM 0.1",
    ],
)
def test_unsupported_declaration_reports_source_location(tmp_path, declaration):
    parfile = tmp_path / "noise.par"
    parfile.write_text(f"PSR J0437-4715\n{declaration}\n")

    with pytest.raises(ValueError) as exc:
        diagnostic.main([str(parfile), str(tmp_path / "prepared.feather")])
    assert f"{parfile}:2:" in str(exc.value)


def test_literal_none_matches_only_the_preserved_string(
    tmp_path, capsys, prepared_pulsar
):
    parfile = tmp_path / "noise.par"
    parfile.write_text("TNECORR -pta None 0.1\n")

    assert diagnostic.main([str(parfile), str(tmp_path / "prepared.feather")]) == 0
    output = capsys.readouterr().out
    assert "pta\t1\t1\n" in output
    assert "line\tselected_rows\n1\t1\n" in output
    assert "matched_declarations\trows\n0\t3\n1\t1\n" in output


def test_missing_flag_is_not_silently_replaced(tmp_path, prepared_pulsar):
    parfile = tmp_path / "noise.par"
    parfile.write_text("TNECORR -fe UWL 0.1\n")

    with pytest.raises(KeyError, match="fe"):
        diagnostic.main([str(parfile), str(tmp_path / "prepared.feather")])
