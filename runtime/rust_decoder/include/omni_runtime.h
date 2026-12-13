#ifndef OMNI_RUNTIME_H
#define OMNI_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OMNI_RUNTIME_ABI_VERSION 1u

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
    OMNI_CHUNK_ICC_PROFILE = 13
} OmniChunkType;

/** Opaque handle to a parsed, CRC-verified, indexed .omni container. */
typedef struct OmniHandle OmniHandle;

/** Random-access seek result for streaming audio chunks or video GOPs. */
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

/** Parsed OmniImage-V3 ("O3") System-1 bitstream sub-header. */
typedef struct OmniV3Header {
    uint16_t orig_h;
    uint16_t orig_w;
    uint32_t gain_bytes;
    uint32_t z_bytes;
    uint32_t y_bytes;
    uint32_t res8_mask_bytes;
    uint32_t res8_bytes;
} OmniV3Header;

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

/** Serialize the full chunk + audio/video streaming index to JSON. Free via omni_free_string. */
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

/** Seek to `target_ms` in an audio chunk stream or video GOP stream. */
int32_t omni_seek_ms(const OmniHandle *handle, uint64_t target_ms, OmniSeekResult *out_result);

/** Parse the OmniImage-V3 ("O3") header from BASE_SCAFFOLD if present. */
int32_t omni_parse_v3_header(const OmniHandle *handle, OmniV3Header *out_v3);

/** Free a NUL-terminated string allocated by omni_get_header_json / omni_get_index_json. */
void omni_free_string(char *s);

/** Free a byte buffer allocated by omni_read_chunk. */
void omni_free_buffer(uint8_t *buf, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* OMNI_RUNTIME_H */
