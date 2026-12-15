"""336-Criterion Forensic Evaluation Suite (110 Image + 116 Audio + 110 Video)."""
from benchmarks.forensic100.audio_116 import score_audio_100plus
from benchmarks.forensic100.image_110 import score_image_100plus
from benchmarks.forensic100.video_110 import score_video_100plus

__all__ = ["score_image_100plus", "score_audio_100plus", "score_video_100plus"]
