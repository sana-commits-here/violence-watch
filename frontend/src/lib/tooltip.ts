/** One floating tooltip shared by every chart. Call with html to show, null to hide. */
let el: HTMLDivElement | null = null;

export function tip(evt: { clientX: number; clientY: number }, html: string | null) {
  if (typeof document === "undefined") return;
  if (!el) {
    el = document.createElement("div");
    el.className = "vw-tip";
    document.body.appendChild(el);
  }
  if (!html) {
    el.classList.remove("show");
    return;
  }
  el.innerHTML = html;
  const x = Math.min(evt.clientX + 14, window.innerWidth - el.offsetWidth - 8);
  el.style.left = `${x}px`;
  el.style.top = `${Math.max(8, evt.clientY - el.offsetHeight - 12)}px`;
  el.classList.add("show");
}
