/**
 * content_script.js — Detects `.omni` media links on any web page and offers
 * one-click zero-server WebGPU playback inside the OmniCodec extension viewer.
 */

(() => {
  const OMNI_EXT_RE = /\.omni(?:$|\?|#)/i;

  function enhanceOmniLinks() {
    const links = document.querySelectorAll("a[href]");
    for (const link of links) {
      if (link.dataset.omniEnhanced) continue;
      const href = link.href || "";
      if (!OMNI_EXT_RE.test(href)) continue;
      link.dataset.omniEnhanced = "1";
      link.addEventListener("click", (evt) => {
        if (evt.metaKey || evt.ctrlKey || evt.shiftKey) return;
        evt.preventDefault();
        chrome.runtime.sendMessage({ type: "OMNI_OPEN_PLAYER", url: href });
      });
    }
  }

  enhanceOmniLinks();
  const obs = new MutationObserver(() => enhanceOmniLinks());
  if (document.body) {
    obs.observe(document.body, { childList: true, subtree: true });
  }
})();
