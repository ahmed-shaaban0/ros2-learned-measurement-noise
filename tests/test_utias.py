import numpy as np
import pytest

from markerloc import utias


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A made-up recording: driving along x at 1 m/s, one landmark, one robot."""
    seconds = np.concatenate([np.arange(0, 5, 0.1), np.arange(8, 10, 0.1)]) + 1000.0
    x = seconds - 1000.0
    files = {
        "Barcodes": [[1, 5], [6, 72]],
        "Landmark_Groundtruth": [[6, 20.0, 3.0, 0.0, 0.0]],
        "Robot1_Groundtruth": np.stack([seconds, x, 0 * x, 0 * x], axis=1),
        "Robot1_Odometry": np.stack([seconds, 1 + 0 * x, 0 * x], axis=1),
        # A landmark, another robot, an unknown code, and one in the gap.
        "Robot1_Measurement": [
            [1002.05, 72, np.hypot(17.95, 3.0) + 0.1, np.arctan2(3.0, 17.95) - 0.02],
            [1002.05, 5, 1.0, 0.0],
            [1002.05, 99, 1.0, 0.0],
            [1006.0, 72, 1.0, 0.0],
        ],
    }
    (tmp_path / "MRCLAM2").mkdir()
    for name, rows in files.items():
        path = tmp_path / "MRCLAM2" / f"{name}.dat"
        np.savetxt(path, rows, header="made up", fmt="%.6f")
        digest = utias.hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        monkeypatch.setitem(utias.CHECKSUMS, f"MRCLAM2/{name}.dat", digest)
    return tmp_path


def test_reading_and_errors(folder):
    run = utias.read_run(2, 1, folder)
    assert run.ids.tolist() == [6]
    assert np.allclose(utias.sighting_errors(run), [[0.1, -0.02]], atol=1e-5)
    assert utias.travel(run, 3.0) == pytest.approx(3.0)


def test_a_changed_file_is_refused(folder):
    path = folder / "MRCLAM2" / "Barcodes.dat"
    path.write_text(path.read_text() + "7 8\n")
    with pytest.raises(ValueError, match="checksum"):
        utias.read_run(2, 1, folder)
