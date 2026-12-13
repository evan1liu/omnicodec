#ifndef OMNI_RUNTIME_H
#define OMNI_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OMNI_RUNTIME_ABI_VERSION 2u

/** Canonical Pure 2026 V4 System-1 decoder model identifiers (ZERO VLM on decode). */
#define OMNI_MODEL_IMAGE_BASE_DECODER   "image_base_decoder"
#define OMNI_MODEL_IMAGE_RES8_DECODER   "image_res8_decoder"
#define OMNI_MODEL_IMAGE_RES8_PRIOR     "image_res8_prior"
#define OMNI_MODEL_AUDIO_V4_PREDICTOR   "audio_v4_predictor"
#define OMNI_MODEL_AUDIO_V5_ADAPTER     "audio_v5_decoder_adapter"
#define OMNI_MODEL_AUDIO_V5_TEMPORAL    "audio_v5_temporal"
#define OMNI_MODEL_VIDEO_DCVC_DECODER   "video_dcvc_uf_decoder"

#define OMNI_AUDIO_V4_SAMPLE_RATE       48000u
#define OMNI_AUDIO_V4_CHANNELS          2u
#define OMNI_AUDIO_V4_FRAME_MS          80u

/** Status codes returned by OmniCodec native runtime C-ABI calls. */
typedef enum OmniStatus {
    OMNI_OK = 0,
    OMNI_ERR_INVALID_ARG = -1,
    OMNI_ERR_IO = -2,
    OMNI_ERR_FORMAT = -3,
    OMNI_ERR_CRC = -4,
    OMNI_ERR_OUT_OF_RANGE = -5,
    OMNI_ERR_RANS = -6,
    OMNI_ERR_ORT = -7,
    OMNI_ERR_INTERNAL = -99
} OmniStatus;

/** Typed payload chunk IDs matching omnicodec/container.py ChunkType. */
typedef enum OmniChunkType {
    OMNI_CHUNK_BASE_SCAFFOLD = 1,
    OMNI_CHUNK_SEMANTIC_HINT = 2,
    OMNI_CHUNK_ROI_PATCHES = 3,
    OMNI_CHUNK_VECTOR_SVG = 4,
    OMNI_CHUNK_AUDIO_TOKENS = 5,
    OMNI_CHUNK_VIDEO_BASE_STREAM = 6,
    OMNI_CHUNK_VIDEO_BG_IMAGE = 7,
    OMNI_CHUNK_VIDEO_AUDIO_STREAM = 8,
    OMNI_CHUNK_VIDEO_MASK_STREAM = 9,
    OMNI_CHUNK_EXTRA_BLOB = 10,
    OMNI_CHUNK_ALPHA_MASK = 11,
    OMNI_CHUNK_LOSSLESS_PATCHES = 12,
    OMNI_CHUNK_ICC_PROFILE = 13,
    OMNI_CHUNK_VIDEO_HDR_METADATA = 14
} OmniChunkType;

/** Opaque handle to a parsed, CRC-verified, indexed .omni container. */
typedef struct OmniHandle OmniHandle;

/** Random-access seek result for streaming 48 kHz stereo audio windows or ~2s video GOPs. */
typedef struct OmniSeekResult {
    uint32_t found;
    uint32_t chunk_index;
    uint32_t sub_index;
    uint64_t start_ms;
    uint64_t end_ms;
    uint64_t frame_index;
    uint64_t byte_offset;
    uint64_t byte_length;
} OmniSeekResult;

/** Parsed OmniImage-V4 ("OMV4", Microsoft CVPR 2026 DCVC-UF-Intra + Sparse 8x) bitstream header. */
typedef struct OmniV4ImageHeader {
    uint8_t format_v4;
    uint8_t qp;
    uint8_t flags;
    uint8_t reserved;
    uint16_t orig_h;
    uint16_t orig_w;
    uint32_t gain_bytes;
    uint32_t z_bytes;
    uint32_t y_bytes;
    uint32_t res8_bytes;
} OmniV4ImageHeader;

/** Parsed OmniAudio-V4 ("OA4\x01", April 2026 MOSS-Audio-Tokenizer-v2 48 kHz Native Stereo) header. */
typedef struct OmniAudioV4Header {
    uint8_t n_codebooks;
    uint8_t coded_with_predictor;
    uint8_t channels;
    uint8_t reserved;
    uint16_t window_frames;
    uint16_t rans_chunks_count;
    uint32_t total_frames_12_5hz;
    uint32_t sample_rate;
    uint32_t orig_samples_48k;
    float headroom_scale;
} OmniAudioV4Header;

/** Return static semantic version string of the native OmniCodec runtime. */
const char *omni_runtime_version(void);

/** Return thread-local last error message (empty string if last call succeeded). */
const char *omni_last_error(void);

/** Open and CRC-verify an in-memory .omni container buffer (zero-copy indexed). */
int32_t omni_open_buffer(const uint8_t *data, size_t len, OmniHandle **out_handle);

/** Open and CRC-verify a .omni container from a UTF-8 filesystem path. */
int32_t omni_open_file(const char *path, OmniHandle **out_handle);

/** Destroy an OmniHandle and release all associated memory. */
void omni_close(OmniHandle *handle);

/** Serialize the parsed OmniHeader to a newly allocated UTF-8 JSON string. Free via omni_free_string. */
int32_t omni_get_header_json(const OmniHandle *handle, char **out_json);

/** Serialize the full chunk + V4 image/audio/video streaming index to JSON. Free via omni_free_string. */
int32_t omni_get_index_json(const OmniHandle *handle, char **out_json);

/** Return the total number of typed payload chunks in the container. */
size_t omni_chunk_count(const OmniHandle *handle);

/**
 * Decompress and return payload bytes for chunk `index`.
 * Caller must release `*out_buf` via `omni_free_buffer(*out_buf, *out_len)`.
 */
int32_t omni_read_chunk(
    const OmniHandle *handle,
    size_t index,
    uint8_t **out_buf,
    size_t *out_len,
    uint8_t *out_chunk_type
);

/** Seek to `target_ms` in an OmniAudio-V4 window stream or OmniVideo-V4 DCVC-UF HT-L GOP stream. */
int32_t omni_seek_ms(const OmniHandle *handle, uint64_t target_ms, OmniSeekResult *out_result);

/** Parse the OmniImage-V4 ("OMV4") header from BASE_SCAFFOLD if present. */
int32_t omni_parse_v4_image_header(const OmniHandle *handle, OmniV4ImageHeader *out_v4);

/** Parse the OmniAudio-V4 ("OA4\x01") header from AUDIO_TOKENS if present. */
int32_t omni_parse_v4_audio_header(const OmniHandle *handle, OmniAudioV4Header *out_aud4);

/** Free a NUL-terminated string allocated by omni_get_header_json / omni_get_index_json. */
void omni_free_string(char *s);

/** Free a byte buffer allocated by omni_read_chunk. */
void omni_free_buffer(uint8_t *buf, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* OMNI_RUNTIME_H */
