import numpy as np
import pytest

import src.detectors.video.video_processor as video_module
from src.detectors.video.video_processor import VideoProcessor


class FakeBatch:
    def asnumpy(self):
        return np.zeros((16, 4, 4, 3), dtype=np.uint8)


class FakeVideoReader:
    last_indices = None

    def __init__(self, path, ctx):
        self.path = path
        self.ctx = ctx

    def __len__(self):
        return 40

    def get_batch(self, indices):
        FakeVideoReader.last_indices = np.asarray(indices)
        return FakeBatch()


class EmptyVideoReader:
    def __init__(self, path, ctx):
        pass

    def __len__(self):
        return 0

    def get_batch(self, indices):
        raise AssertionError(
            "get_batch must not be called for an empty video"
        )


def test_missing_video_raises_file_not_found(tmp_path):
    processor = VideoProcessor()
    missing_file = tmp_path / "missing.mp4"

    with pytest.raises(FileNotFoundError):
        processor.extract_uniform_frames(missing_file)


def test_extracts_uniform_frames(tmp_path, monkeypatch):
    video_file = tmp_path / "sample.mp4"
    video_file.write_bytes(b"fake video")

    monkeypatch.setattr(
        video_module, "VideoReader", FakeVideoReader
    )
    monkeypatch.setattr(
        video_module, "cpu", lambda index: "cpu"
    )

    processor = VideoProcessor(num_frames=16)
    frames = processor.extract_uniform_frames(video_file)

    assert len(frames) == 16
    assert all(isinstance(frame, np.ndarray) for frame in frames)
    assert all(frame.shape == (4, 4, 3) for frame in frames)

    expected_indices = np.linspace(0, 39, 16, dtype=int)
    np.testing.assert_array_equal(
        FakeVideoReader.last_indices,
        expected_indices
    )


def test_empty_video_raises_value_error(tmp_path, monkeypatch):
    video_file = tmp_path / "empty.mp4"
    video_file.write_bytes(b"fake video")

    monkeypatch.setattr(
        video_module, "VideoReader", EmptyVideoReader
    )
    monkeypatch.setattr(
        video_module, "cpu", lambda index: "cpu"
    )

    processor = VideoProcessor(num_frames=16)

    with pytest.raises(ValueError, match="contains no frames"):
        processor.extract_uniform_frames(video_file)
