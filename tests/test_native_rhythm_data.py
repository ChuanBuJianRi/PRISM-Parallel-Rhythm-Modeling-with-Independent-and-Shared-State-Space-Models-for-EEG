"""Check R3 input timing, local target geometry and subject partitions."""

from zipfile import ZipFile

import numpy as np
import pytest

from Datasets.eegmmidb.electrodes import _ELECTRODE_POSITIONS
from Preprocessing import native_rhythm as rhythm


def _edf():
    names = list(reversed(_ELECTRODE_POSITIONS))
    header = bytearray(b" " * (256 * 66))
    header[184:192] = b"16896   "
    header[192:197] = b"EDF+C"
    header[236:256] = b"60      1       65  "

    def fields(offset, width, values):
        start = 256 + 65 * offset
        header[start:start + 65 * width] = b"".join(str(v).encode().ljust(width) for v in values)

    fields(0, 16, [n.upper() + "." for n in names] + ["EDF Annotations"])
    for offset, value in [(96, "uV"), (104, -2000), (112, 2000), (120, -1000), (128, 1000)]:
        fields(offset, 8, [value] * 65)
    fields(216, 8, [160] * 64 + [16])
    raw = np.zeros((60, 64 * 160 + 16), dtype="<i2")
    raw[:, :64 * 160] = np.arange(160)[None, :].repeat(64, axis=0).reshape(-1)
    for trial in range(15):
        cue = f"+{4 * trial}\x154.0\x14T{1 + trial % 2}\x14\x00".encode()
        raw[4 * trial, -16:].view(np.uint8)[:len(cue)] = list(cue)
    return bytes(header) + raw.tobytes(), names


def test_native_electrodes_calibration_and_full_trial():
    data, names = _edf()
    x, targets, labels, channels = rhythm._read_run(data)
    assert channels == names
    assert x.shape == (15, 64, 560) and x.dtype == np.float32
    assert targets.shape == (15, 3, 6, 2) and targets.dtype == np.float32
    np.testing.assert_array_equal(labels, np.arange(15) % 2)
    np.testing.assert_array_equal(x[0, 0], 2 * (np.arange(80, 640) % 160))
    np.testing.assert_allclose(targets, np.log(1e-8))
    with pytest.raises(ValueError, match="complete"):
        rhythm._read_run(data.replace(b"4.0\x14T1", b"3.9\x14T1", 1))
    with pytest.raises(ValueError, match="microvolts"):
        rhythm._read_run(data.replace(b"uV", b"mV", 1))


def test_future_target_uses_only_the_expected_frame_and_triplet():
    names = list(_ELECTRODE_POSITIONS)
    x = np.zeros((15, 64, 560))
    x[:, :, :320] = np.random.default_rng(0).normal(size=(15, 64, 320))
    t = np.arange(80) / 160
    x[2, names.index("C1"), 400:480] = 2 * np.cos(2 * np.pi * 10 * t)
    x[2, names.index("P4"), 480:] = np.sin(2 * np.pi * 26 * t)
    target = rhythm._targets(x, names)
    expected = np.full((15, 3, 6, 2), np.log(1e-8), dtype=np.float32)
    for slot, site, values in [(1, "C3", -np.cos(2 * np.pi * 10 * t)),
                               (2, "P4", np.sin(2 * np.pi * 26 * t))]:
        window = np.hanning(80)
        power = abs(np.fft.rfft(window * (values - values.mean()))) ** 2 / (window @ window)
        expected[2, slot, rhythm.SITES.index(site)] = np.log(
            np.array([power[[5, 6]].mean(), power[[9, 10, 11, 12, 13]].mean()]) + 1e-8
        )
    np.testing.assert_allclose(target, expected, atol=1e-6)
    np.testing.assert_array_equal(target, rhythm._targets(x[:, ::-1], names[::-1]))


def test_native_subject_protocol_and_archive_checks(tmp_path):
    train, val, test = rhythm.TRAIN_IDS, rhythm.VAL_IDS, rhythm.TEST_IDS
    assert (len(train), len(val), len(test)) == (24, 8, 72)
    assert val == (6, 20, 43, 45, 83, 90, 93, 103)
    assert set(train + val + test) == set(range(1, 110)) - {88, 92, 100, 104, 109}
    archive, dest = tmp_path / "source.zip", tmp_path / "cache"
    with ZipFile(archive, "w") as source:
        source.writestr("S001/S001R04.edf", b"")
    with pytest.raises(ValueError, match="Missing"):
        rhythm.prepare(archive, dest)
    with ZipFile(archive, "a") as source:
        source.writestr("copy/S001/S001R04.edf", b"")
    with pytest.raises(ValueError, match="Duplicate"):
        rhythm.prepare(archive, dest)
    dest.mkdir()
    with pytest.raises(FileExistsError):
        rhythm.prepare(archive, dest)
