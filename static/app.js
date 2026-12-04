/* Shared helpers for every page. */
const VW = (() => {
    // Same values as the CSS variables in style.css (read here directly, because this
    // script runs before the stylesheet is applied).
    const colors = { good: "#0aac23", warning: "#fbb315", critical: "#dc3c3d",
                     s1: "#338ced", s2: "#e76624", line: "#303030", ink2: "#9c9c9c" };

    /** Status colour for a violence probability (0-1): the same cut-offs everywhere. */
    function probColor(p) {
        if (p === null || p === undefined) return "#555";
        if (p >= 0.85) return colors.critical;   // alert threshold
        if (p >= 0.5) return colors.warning;     // over the decision line
        return colors.good;
    }
    const pct = p => (p === null || p === undefined) ? "–" : (p * 100).toFixed(1) + "%";
    const fmtTime = s => { s = Math.max(0, s); const m = Math.floor(s / 60); return m + ":" + String(Math.floor(s % 60)).padStart(2, "0"); };

    // One floating tooltip shared by all charts.
    let tipEl;
    function tip(evt, html) {
        tipEl = tipEl || Object.assign(document.body.appendChild(document.createElement("div")), { className: "tip" });
        if (!html) { tipEl.classList.remove("show"); return; }
        tipEl.innerHTML = html;
        const x = Math.min(evt.clientX + 14, window.innerWidth - tipEl.offsetWidth - 8);
        tipEl.style.left = x + "px";
        tipEl.style.top = (evt.clientY - tipEl.offsetHeight - 12) + "px";
        tipEl.classList.add("show");
    }

    /** Drop zone: click or drag a file onto `zone`; calls onFile(file). */
    function dropzone(zone, onFile) {
        const input = zone.querySelector("input[type=file]");
        const show = f => { zone.querySelector(".file").textContent = f ? `${f.name} · ${(f.size / 1048576).toFixed(1)} MB` : ""; };
        input.addEventListener("change", () => { show(input.files[0]); if (input.files[0]) onFile(input.files[0]); });
        ["dragenter", "dragover"].forEach(e => zone.addEventListener(e, ev => { ev.preventDefault(); zone.classList.add("over"); }));
        ["dragleave", "drop"].forEach(e => zone.addEventListener(e, ev => { ev.preventDefault(); zone.classList.remove("over"); }));
        zone.addEventListener("drop", ev => { const f = ev.dataTransfer.files[0]; if (f) { show(f); onFile(f); } });
    }

    /** POST a file with upload progress. onProgress(fraction) while sending; resolves with parsed JSON. */
    function upload(url, file, onProgress) {
        return new Promise((resolve, reject) => {
            const xhr = new XMLHttpRequest();
            const form = new FormData();
            form.append("file", file);
            xhr.open("POST", url);
            xhr.setRequestHeader("Accept", "application/json");
            xhr.upload.onprogress = e => e.lengthComputable && onProgress(e.loaded / e.total);
            xhr.upload.onload = () => onProgress(1);
            xhr.onload = () => { try { resolve(JSON.parse(xhr.responseText)); } catch (e) { reject(new Error("The server returned an unexpected answer.")); } };
            xhr.onerror = () => reject(new Error("Could not reach the app. Is it still running?"));
            xhr.send(form);
        });
    }

    /**
     * Probability timeline: one bar per window, height and colour by probability.
     * Hover shows the window; clicking calls onSeek(start). Returns setTime(t) to move the playhead.
     */
    function timeline(el, windows, duration, onSeek) {
        el.innerHTML = "";
        const span = Math.max(duration, windows.length ? windows[windows.length - 1].end : 0) || 1;
        const bars = windows.map(w => {
            const b = document.createElement("div");
            b.className = "seg";
            b.style.position = "absolute";
            b.style.bottom = "0";
            b.style.left = (w.start / span * 100) + "%";
            b.style.width = `calc(${(w.end - w.start) / span * 100}% - 2px)`;   // 2px gap between bars
            b.style.height = Math.max(8, w.p * 100) + "%";
            b.style.background = probColor(w.p);
            const when = w.label || `${fmtTime(w.start)}–${fmtTime(w.end)}`;
            b.addEventListener("mousemove", e => tip(e, `<b>${when}</b><br>violence ${pct(w.p)}${w.model ? "<br><span class='muted'>" + w.model + "</span>" : ""}`));
            b.addEventListener("mouseleave", e => tip(e, null));
            b.addEventListener("click", () => onSeek && onSeek(w.seek !== undefined ? w.seek : w.start));
            el.appendChild(b);
            return b;
        });
        const head = document.createElement("div");
        head.className = "playhead";
        el.appendChild(head);
        return function setTime(t) {
            head.style.left = Math.min(100, (t / span) * 100) + "%";
            let cur = -1;
            windows.forEach((w, i) => { if (cur < 0 && t >= w.start && t < w.end) cur = i; });
            bars.forEach((b, i) => b.classList.toggle("current", i === cur));
            return cur < 0 ? null : windows[cur];
        };
    }

    /** Ring gauge: call with a probability (0-1) or null. */
    function gauge(el) {
        const r = 80, c = 2 * Math.PI * r;
        el.innerHTML = `<svg viewBox="0 0 190 190"><circle class="track" cx="95" cy="95" r="${r}" fill="none" stroke-width="14"/>
            <circle class="fill" cx="95" cy="95" r="${r}" fill="none" stroke-width="14" stroke-linecap="round"
            stroke-dasharray="${c}" stroke-dashoffset="${c}"/></svg>
            <div class="center"><div class="pct">–</div><div class="lbl">violence probability</div></div>`;
        const fill = el.querySelector(".fill"), num = el.querySelector(".pct"), lbl = el.querySelector(".lbl");
        return (p, label) => {
            fill.style.strokeDashoffset = (c * (1 - (p || 0))) + "px";
            fill.style.stroke = probColor(p);
            num.textContent = p === null || p === undefined ? "–" : Math.round(p * 100) + "%";
            if (label) lbl.textContent = label;
        };
    }

    // Camera indicator in the top bar, on every page.
    async function camPill() {
        const pill = document.getElementById("camPill");
        if (!pill) return;
        try {
            const s = await (await fetch("/live_status", { cache: "no-store" })).json();
            const on = !!s.running;
            pill.classList.toggle("on", on);
            pill.querySelector(".txt").textContent = on ? (s.starting ? "Camera starting" : "Camera on") : "Camera off";
        } catch (e) { /* app restarting */ }
        setTimeout(camPill, 3000);
    }
    document.addEventListener("DOMContentLoaded", camPill);

    return { colors, probColor, pct, fmtTime, tip, dropzone, upload, timeline, gauge };
})();
