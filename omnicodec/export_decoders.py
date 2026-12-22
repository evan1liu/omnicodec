"""Top-level alias & CLI entrypoint for `omnicodec.export.export_decoders`."""

from omnicodec.export.export_decoders import (
    COREML_MLPROGRAM_SUPPORTED_OPS,
    DEFAULT_FROZEN_TAG,
    MAGIC_OMPE,
    MAGIC_OMVT,
    MANIFEST_SCHEMA_VERSION,
    WEBGPU_SUPPORTED_OPS,
    DecoderParityMetrics,
    ExportArtifact,
    ExportConfig,
    export_all_decoders,
    export_pulse_entropy_sidecar,
    export_single_decoder,
    export_video_z_tables_sidecar,
    main,
    verify_onnx_parity,
    verify_runtime_manifest,
)

__all__ = [
    "COREML_MLPROGRAM_SUPPORTED_OPS",
    "DEFAULT_FROZEN_TAG",
    "MAGIC_OMPE",
    "MAGIC_OMVT",
    "MANIFEST_SCHEMA_VERSION",
    "WEBGPU_SUPPORTED_OPS",
    "DecoderParityMetrics",
    "ExportArtifact",
    "ExportConfig",
    "export_all_decoders",
    "export_pulse_entropy_sidecar",
    "export_single_decoder",
    "export_video_z_tables_sidecar",
    "main",
    "verify_onnx_parity",
    "verify_runtime_manifest",
]

if __name__ == "__main__":
    raise SystemExit(main())
