"""Single-episode LeRobot wrist stream in simulator time."""

from fractions import Fraction
import numpy as np
import shutil
from .vision import pixels, HEIGHT, WIDTH

KEY = "observation.images.wrist"
TEMPLATE = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"


def attach(root, frames, info, rows, summary, camera="wrist"):
    key = f"observation.images.{camera}"
    import av

    if len(rows) != 1:
        raise ValueError("Record one synchronized Studio episode at a time")
    fps = info["fps"]
    n = info["total_frames"]
    path = root / TEMPLATE.format(video_key=key, chunk_index=0, file_index=0)
    path.parent.mkdir(parents=True)
    low = np.full(3, 255.0)
    high = np.zeros(3)
    sums = np.zeros(3)
    squares = np.zeros(3)
    if frames.is_file():
        # Native Studio already encoded this episode. Preserve its timestamps.
        shutil.copyfile(frames, path)
        with av.open(str(path)) as reader:
            for image in reader.decode(video=0):
                rgb = image.to_ndarray(format="rgb24").reshape(-1, 3).astype(np.float32)
                low = np.minimum(low, rgb.min(0))
                high = np.maximum(high, rgb.max(0))
                sums += rgb.sum(0, dtype=np.float64)
                squares += np.square(rgb).sum(0, dtype=np.float64)
    else:
        with av.open(str(path), mode="w") as out:
            stream = out.add_stream("h264_videotoolbox", rate=fps)
            stream.width = WIDTH
            stream.height = HEIGHT
            stream.pix_fmt = "yuv420p"
            stream.bit_rate = 4_000_000
            for i in range(n):
                data = pixels(frames / f"{camera}-{i}.bgra")
                rgb = data[:, :, :3][:, :, ::-1].reshape(-1, 3).astype(np.float32)
                low = np.minimum(low, rgb.min(0))
                high = np.maximum(high, rgb.max(0))
                sums += rgb.sum(0, dtype=np.float64)
                squares += np.square(rgb).sum(0, dtype=np.float64)
                frame = av.VideoFrame.from_ndarray(data, format="bgra")
                frame.pts = i
                frame.time_base = Fraction(1, fps)
                for packet in stream.encode(frame):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
    with av.open(str(path)) as reader:
        times = [float(f.pts * f.time_base) for f in reader.decode(video=0)]
    if len(times) != n or not np.allclose(times, np.arange(n) / fps, rtol=0, atol=1e-5):
        raise ValueError("Wrist stream out of sync with control frames")
    info["video_path"] = TEMPLATE
    info["features"][key] = dict(
        dtype="video",
        shape=[HEIGHT, WIDTH, 3],
        names=["height", "width", "channels"],
        info={
            "video.height": HEIGHT,
            "video.width": WIDTH,
            "video.codec": "h264",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": fps,
            "video.channels": 3,
            "has_audio": False,
        },
    )
    row = rows[0]
    for field, value in (
        ("chunk_index", 0),
        ("file_index", 0),
        ("from_timestamp", 0.0),
        ("to_timestamp", n / fps),
    ):
        row[f"videos/{key}/{field}"] = value
    count = n * HEIGHT * WIDTH
    mean = sums / count
    std = np.sqrt(np.maximum(0, squares / count - mean**2))
    summary[key] = {
        k: (v / 255).reshape(3, 1, 1).tolist()
        for k, v in dict(min=low, max=high, mean=mean, std=std).items()
    }
    summary[key]["count"] = [n]
    for k, v in summary[key].items():
        row[f"stats/{key}/{k}"] = v
