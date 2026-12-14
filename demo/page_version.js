page => {
    // Each launch builds a new numbered Gradio event table and in-memory state.
    const config = window.gradio_config;
    const root = new URL(config?.root || location.pathname, location.href);
    const api = root.pathname.replace(/\/$/, "") + (config?.api_prefix || "/gradio_api") + "/";
    const send = window.fetch.bind(window);
    let stale = false;

    function notify() {
        if (stale) return;
        stale = true;
        const notice = document.createElement("aside");
        notice.setAttribute("role", "alert");
        notice.id = "playdiffusion-reload";
        notice.style.cssText = "position:fixed;inset:auto 0 0;z-index:2147483647;padding:1rem;" +
            "color:white;background:#583600;text-align:center;font:1rem/1.5 system-ui";
        notice.textContent = "PlayDiffusion restarted. Copy any unsaved text, then reload to continue. ";
        const button = document.createElement("button");
        button.textContent = "Reload page";
        button.style.cssText = "cursor:pointer;padding:.4rem .8rem;background:white;color:#352100;border-radius:.5rem";
        button.onclick = () => location.reload();
        notice.append(button);
        document.body.append(notice);
    }

    // Only tag this app's Gradio POSTs. A request can race with a restart even
    // when the tab has just checked the server ID.
    window.fetch = async (input, init) => {
        if ((init?.method || input?.method)?.toUpperCase() !== "POST") return send(input, init);
        const url = new URL(input?.url || input, location.href);
        if (url.origin !== location.origin || !url.pathname.startsWith(api)) return send(input, init);
        const headers = new Headers(init?.headers || input?.headers);
        headers.set("X-PlayDiffusion-Page", page);
        const response = await send(input, {...init, headers});
        if (response.status === 409 && response.headers.get("X-PlayDiffusion-Reload")) notify();
        return response;
    };

    async function check() {
        if (stale || document.hidden || config?.app_id == null) return;
        try {
            const response = await send(api + "app_id", {cache: "no-store"});
            if (!response.ok) return;
            const current = await response.json();
            if (current.app_id != null && current.app_id !== config.app_id) notify();
        } catch {
            // A network interruption alone does not mean the page is out of date.
        }
    }
    window.addEventListener("focus", check);
    window.addEventListener("pageshow", check);
    document.addEventListener("visibilitychange", check);
    check();
}
