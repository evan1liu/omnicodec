/**
 * background.js — MV3 Service Worker for Chrome / Edge / Arc / Safari Web Extension.
 * Intercepts `.omni` links or tab navigations and opens them in the zero-server WebGPU player.
 */

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.type === "OMNI_OPEN_PLAYER" && typeof msg.url === "string") {
    const playerUrl = chrome.runtime.getURL(`player.html?src=${encodeURIComponent(msg.url)}`);
    chrome.tabs.create({ url: playerUrl });
    sendResponse({ ok: true, playerUrl });
    return true;
  }
  return false;
});
