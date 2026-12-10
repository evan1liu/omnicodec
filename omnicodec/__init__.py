"""OmniCodec (.omni): Auto-routing semantic neural media codec."""

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass

from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute

__version__ = "0.1.0"
__all__ = ["ChunkType", "OmniContainer", "OmniHeader", "OmniRoute", "__version__"]
