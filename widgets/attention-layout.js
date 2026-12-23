// MyST reserves a fixed aspect ratio. Let the diagram and its caption determine the height.
(() => {
  const wrapper = window.frameElement?.parentElement;
  if (wrapper?.style.paddingBottom !== "60%") return;
  document.documentElement.style.overflowY = "hidden";
  wrapper.style.paddingBottom = "0";
  new ResizeObserver(() => {
    wrapper.style.height = Math.ceil(document.body.getBoundingClientRect().height) + "px";
  }).observe(document.body);
})();
