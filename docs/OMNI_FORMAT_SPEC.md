# OmniCodec (`.omni`) Container Format Specification — v1

- **Status:** Published Specification (v1.0.0) · **URL:** `https://omnicodec.org/spec`
- **Media Type (IANA Vendor Tree):** `application/vnd.omnicodec.omni` (IANA Registration Ticket `#1499931`) · **Extension:** `.omni`
- **Apple UTI:** `org.omnicodec.omni` (conforms to `public.data`, `public.content`, `public.audiovisual-content`)
- **Reference Implementation:** `https://github.com/evan1liu/omnicodec/blob/main/omnicodec/container.py`

## 1. Overview
`.omni` is a unified, self-describing binary container for end-to-end neural media compression across images, 48 kHz stereo audio, and video (with optional audio and HDR metadata). All multi-byte integers are unsigned **big-endian** (network byte order). Minimum valid size is 17 bytes.

## 2. Binary Wire Format
| Offset | Size | Field | Type | Description |
|---:|---:|---|---|---|
| `0` | 4 B | `magic` | `char[4]` | Constant US-ASCII `"OMNI"` (`0x4F 0x4D 0x4E 0x49`). |
| `4` | 1 B | `format_version` | `uint8` | Container version; MUST be `0x01` for v1. |
| `5` | 1 B | `flags` | `uint8` | Reserved bitfield; MUST be `0x00` in v1. |
| `6` | 1 B | `route_id` | `uint8` | Modality & codec route (`10..13` image, `20..22` audio, `30..33` video). |
| `7` | 4 B | `header_len` | `uint32` | Byte length of `header_zstd` immediately following offset 11. |
| `11` | `header_len` | `header_zstd` | `byte[]` | RFC 8878 Zstandard frame (`28 B5 2F FD`) decoding to a MessagePack map. |
| `11+header_len` | 2 B | `num_chunks` | `uint16` | Count of typed payload chunks that follow. |
| variable | variable | `chunks[]` | `Chunk[]` | Sequence of `num_chunks` typed chunks (Section 2.3). |
| `EOF-4` | 4 B | `crc32` | `uint32` | IEEE 802.3 CRC-32 (`zlib.crc32`) over bytes `[0 .. EOF-4)`. |

### 2.1 Route Identifiers (`route_id`)
- **Image:** `10` (`0x0A`) `IMAGE_VECTOR`, `11` (`0x0B`) `IMAGE_DOCUMENT_UI`, `12` (`0x0C`) `IMAGE_PHOTO`, `13` (`0x0D`) `IMAGE_ILLUSTRATION`.
- **Audio:** `20` (`0x14`) `AUDIO_SPEECH`, `21` (`0x15`) `AUDIO_MUSIC`, `22` (`0x16`) `AUDIO_AMBIENT_SFX`.
- **Video:** `30` (`0x1E`) `VIDEO_TALKING_HEAD`, `31` (`0x1F`) `VIDEO_SCREEN`, `32` (`0x20`) `VIDEO_GENERAL`, `33` (`0x21`) `VIDEO_STATIC_CAM`.

### 2.2 Header MessagePack Schema (`header_zstd`)
UTF-8 keyed MessagePack map (`use_bin_type=true`): `route` (int), `media_type` (`"image"|"audio"|"video"`), `route_name` (str), `quality` (`0..100`), `w`/`h` (int pixels), `fps` (float), `sr`/`ch` (int Hz/channels), `dur` (int ms), `orig_sz` (int bytes), `orig_fmt` (str), `model` (str), `extra` (map: ICC/color/EXIF/HDR/model metadata).

### 2.3 Payload Chunks
Each chunk starts with a 6-byte big-endian header: `uint8 chunk_type`, `uint8 comp_flag` (`0x00=RAW`, `0x01=ZSTD` RFC 8878), `uint32 payload_len`, followed by `payload_len` payload bytes (typically integer-arithmetic zero-drift rANS neural latent bitstreams or metadata).
- **`chunk_type` values:** `1` `BASE_SCAFFOLD`, `2` `SEMANTIC_HINT`, `3` `ROI_PATCHES`, `4` `VECTOR_SVG`, `5` `AUDIO_TOKENS`, `6` `VIDEO_BASE_STREAM`, `7` `VIDEO_BG_IMAGE`, `8` `VIDEO_AUDIO_STREAM`, `9` `VIDEO_MASK_STREAM`, `10` `EXTRA_BLOB`, `11` `ALPHA_MASK`, `12` `LOSSLESS_PATCHES`, `13` `ICC_PROFILE`, `14` `VIDEO_HDR_METADATA`.

## 3. Magic Signature & Verified Test Vectors
File identifiers (`libmagic`, Freedesktop `shared-mime-info`, PRONOM) SHOULD match: offset `0` ASCII `OMNI` (`4F 4D 4E 49`), offset `4` `0x01`, offset `5` `0x00`, and offset `11` Zstandard magic `28 B5 2F FD` (`0xFD2FB528` little-endian uint32).
- **Image (`0x0C`):** `4f 4d 4e 49 01 00 0c 00 00 01 b0 28 b5 2f fd 60`
- **Audio (`0x15`):** `4f 4d 4e 49 01 00 15 00 00 01 6e 28 b5 2f fd 60`
- **Video (`0x20`):** `4f 4d 4e 49 01 00 20 00 00 01 f7 28 b5 2f fd 60`

## 4. Security & Interoperability Considerations (RFC 6838)
- **Active content:** None. `.omni` is a passive media container carrying no scripts, macros, external URI fetches, or executable code.
- **Integrity & bounds:** Decoders MUST validate trailing IEEE 802.3 CRC-32 across `[0 .. EOF-4)` prior to decompression, cap maximum Zstandard/MessagePack expanded sizes and `w*h`/`dur`/`num_chunks` allocations to prevent decompression bombs or OOM exhaustion, and bounds-check every length field against remaining bytes. Untrusted inputs SHOULD decode inside sandboxed/memory-safe runtimes.
- **Privacy:** Encoders SHOULD strip sensitive EXIF metadata (e.g., GPS) unless explicitly requested.
- **Encoding & parameters:** `binary` encoding; no required or optional parameters; no fragment identifiers defined; deterministic big-endian framing and integer rANS across x86-64, ARM64, and WebAssembly.
