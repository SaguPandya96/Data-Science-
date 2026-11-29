// Runs before the page paints, so a saved theme never flashes the other one first.
(function () {
  try {
    var saved = localStorage.getItem("appy-theme");
    if (saved === "light" || saved === "dark") document.documentElement.dataset.theme = saved;
  } catch (e) {
    /* storage can be off; the system theme is used then */
  }
})();
