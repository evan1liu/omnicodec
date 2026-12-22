/**
 * omni_container.js — Thin adapter shim delegating `.omni` v1 parsing & CRC-32 to canonical `web_player/omni_parser.js`.
 */

import { decodeMsgPack, decompressZstd } from "./zstd_msgpack.js";
import {
  CHUNK_NAMES,
  ROUTE_NAMES,
  crc32,
  parseOav7Header,
  parseOi5pHeader,
  parseOmniFile,
  routeMediaType,
} from "../../web_player/omni_parser.js";

export {
  CHUNK_NAMES as CHUNK_TYPE_NAMES,
  ROUTE_NAMES,
  crc32,
  decodeMsgPack,
  decompressZstd,
  parseOav7Header,
  parseOi5pHeader,
  parseOmniFile,
  routeMediaType,
};

export const OMNI_MAGIC = "OMNI";
export const OMNI_FORMAT_VERSION = 1;
export const ChunkCompression = Object.freeze({ RAW: 0, ZSTD: 1 });
export const OmniRoute = Object.freeze({
  IMAGE_VECTOR: 10, IMAGE_DOCUMENT_UI: 11, IMAGE_PHOTO: 12, IMAGE_ILLUSTRATION: 13,
  AUDIO_SPEECH: 20, AUDIO_MUSIC: 21, AUDIO_AMBIENT_SFX: 22,
  VIDEO_TALKING_HEAD: 30, VIDEO_SCREEN: 31, VIDEO_GENERAL: 32, VIDEO_STATIC_CAM: 33,
});
export const ChunkType = Object.freeze({
  BASE_SCAFFOLD: 1, SEMANTIC_HINT: 2, ROI_PATCHES: 3, VECTOR_SVG: 4, AUDIO_TOKENS: 5,
  VIDEO_BASE_STREAM: 6, VIDEO_BG_IMAGE: 7, VIDEO_AUDIO_STREAM: 8, VIDEO_MASK_STREAM: 9,
  EXTRA_BLOB: 10, ALPHA_MASK: 11, LOSSLESS_PATCHES: 12, ICC_PROFILE: 13, VIDEO_HDR_METADATA: 14,
});

export function parseOmniContainer(buffer) {
  return parseOmniFile(buffer);
}
