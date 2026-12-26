"""Synthetic EDF and split checks for the four-segment imagery experiment."""

from zipfile import ZipFile

import numpy as np
import pytest
import torch

from Datasets.eegmmidb.montages import STANDARD19_CHANNELS
from Downstream import four_segment_data as mi


def _edf():
    channels, records = 65, 45
    header = bytearray(b" " * (256 * (channels + 1)))
    header[184:192] = str(len(header)).ljust(8).encode()
    header[192:197] = b"EDF+C"
    header[236:244] = str(records).ljust(8).encode()
    header[244:252] = b"1       "
    header[252:256] = b"65  "

    def fields(offset, width, values):
        start = 256 + channels * offset
        header[start:start + channels * width] = b"".join(
            str(v).encode().ljust(width) for v in values
        )

    names = list(reversed(STANDARD19_CHANNELS)) + [f"Aux{i}" for i in range(45)]
    fields(0, 16, names + ["EDF Annotations"])
    for offset, value in [(96, "uV"), (104, -2000), (112, 2000), (120, -1000), (128, 1000)]:
        fields(offset, 8, [value] * channels)
    fields(216, 8, [160] * 64 + [16])
    raw = np.zeros((records, 64 * 160 + 16), dtype="<i2")
    raw[:, 18 * 160:19 * 160] = np.arange(160)  # First canonical channel
    for trial in range(15):
        cue = f"+{3 * trial}\x152.5\x14T{1 + trial % 2}\x14\x00".encode()
        raw[3 * trial, -16:].view(np.uint8)[:len(cue)] = list(cue)
    return bytes(header) + raw.tobytes()


def test_cue_offset_channel_order_and_microvolts():
    payload = _edf()
    x, y = mi._read_run(payload)
    assert x.shape == (15, 19, 320) and x.dtype == np.float32
    np.testing.assert_array_equal(y, np.arange(15) % 2)
    np.testing.assert_array_equal(x[0, 0], 2 * (np.arange(80, 400) % 160))
    assert not x[:, 1:].any()
    with pytest.raises(ValueError, match="Cue ends"):
        mi._read_run(payload.replace(b"2.5\x14T1", b"2.4\x14T1", 1))
    with pytest.raises(ValueError, match="15 left/right"):
        mi._read_run(payload.replace(b"\x14T1", b"\x14T0", 1))


def test_pilot_split_identity_and_order():
    eligible = sorted(set(range(1, 110)) - {88, 92, 100, 104})
    people = np.repeat(eligible, 45)
    train, val, test = mi._partitions(people)
    assert [m.sum() for m in (train, val, test)] == [1080, 360, 3240]
    assert np.stack([train, val, test]).sum(0).max() == 1
    assert np.unique(people[val]).tolist() == [6, 20, 43, 45, 83, 90, 93, 103]
    assert set(people[~(train | val | test)]) == {109}
    with pytest.raises(ValueError, match="45 consecutive"):
        mi._partitions(people[::-1])


def test_frequency_interpolation_and_reference():
    t = torch.arange(320, dtype=torch.float64) / 160
    common = 3 + torch.sin(2 * torch.pi * 5 * t)
    eeg = (torch.cos(2 * torch.pi * 10 * t) + torch.cos(2 * torch.pi * 80 * t)
           + torch.cos(2 * torch.pi * 60 * t) + 7)
    x = torch.stack([common + eeg, common - eeg])[None]
    got = mi._resample(x)
    t_new = torch.arange(400, dtype=torch.float64) / 200
    expected = torch.cos(2 * torch.pi * 10 * t_new) + torch.cos(2 * torch.pi * 80 * t_new)
    torch.testing.assert_close(got, torch.stack([expected, -expected])[None])


def test_archive_checks_and_output_protection(tmp_path):
    archive, output = tmp_path / "mi.zip", tmp_path / "mi.npz"
    with ZipFile(archive, "w") as data:
        data.writestr("S001/S001R04.edf", b"")
    with pytest.raises(ValueError, match="109"):
        mi.prepare_mi(archive, output)
    assert not output.exists()
    with ZipFile(archive, "a") as data:
        data.writestr("duplicate/S001/S001R04.edf", b"")
    with pytest.raises(ValueError, match="Duplicate"):
        mi.prepare_mi(archive, output)
    output.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        mi.prepare_mi(archive, output)
    assert output.read_bytes() == b"preserve"


def test_loader_rejects_wrong_montage(tmp_path):
    path = tmp_path / "wrong.npz"
    np.savez(path, fs=160, names=STANDARD19_CHANNELS[::-1], xyz=mi._XYZ)
    with pytest.raises(ValueError, match="montage"):
        mi.load_mi(path)
