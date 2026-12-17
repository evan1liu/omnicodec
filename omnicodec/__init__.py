"""OmniCodec (.omni): Unified end-to-end neural media codec for Images, Audio, and Video."""

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass

from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute

__version__ = "1.0.0"
__all__ = ["ChunkType", "OmniContainer", "OmniHeader", "OmniRoute", "__version__"]
