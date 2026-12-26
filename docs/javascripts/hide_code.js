function insertHideButtons() {
  const cells = document.querySelectorAll(".celltag_hide_input[id]");
  const chinese = document.documentElement.lang === "zh";

  cells.forEach((cell) => {
    if (cell.classList.contains("button-inserted")) return;

    const inputWrapper = cell.querySelector(".jp-Cell-inputWrapper");
    const inputArea = inputWrapper?.querySelector(".jp-InputArea.jp-Cell-inputArea");

    if (inputWrapper && inputArea) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "show-code-button";

      function setExpanded(expanded) {
        inputArea.style.display = expanded ? "" : "none";
        button.setAttribute("aria-expanded", String(expanded));
        button.textContent = expanded
          ? (chinese ? "▼ 收起代码" : "▼ Hide code")
          : (chinese ? "▶ 展开代码" : "▶ Show code");
      }

      setExpanded(false);
      button.onclick = () => setExpanded(inputArea.style.display === "none");
      inputWrapper.before(button);

      cell.classList.add("button-inserted");
    }
  });
}

window.addEventListener("DOMContentLoaded", insertHideButtons);

const observer = new MutationObserver((mutationsList, observer) => {
  insertHideButtons();
});
observer.observe(document.body, { childList: true, subtree: true });
