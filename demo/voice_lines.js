() => {
    // All sentence edits travel together. The server validates the version and
    // speaker names, and owns the corresponding times and reference files.
    const currentTable = () => document.querySelector("#voice-sentences .sentence-scroll");
    const excerpts = ["#voice-original", "#voice-default-preview", "#voice-preview"];
    const players = ["#voice-source", ...excerpts, "#voice-default-output", "#voice-output"];
    const playerSelector = players.join(",");
    const wave = id => document.querySelector(`${id} #waveform > div`)?.shadowRoot;

    function pausePlayers(ids, except) {
        for (const id of ids) {
            const audio = wave(id)?.querySelector("audio");
            if (audio && audio !== except && !audio.paused) audio.pause();
        }
    }

    function onPlay({target}) {
        if (target.paused) return;
        if (active && active.audio !== target) stop();
        pausePlayers(players, target);
    }

    function bindPlayers() {
        // Media events stay inside WaveSurfer's shadow root. Capture play
        // there so replacing an audio element doesn't lose the listener.
        for (const id of players) wave(id)?.addEventListener("play", onPlay, true);
    }

    function sync(table) {
        const input = document.querySelector("#voice-line-values textarea, #voice-line-values input");
        if (!input || !table) return;
        const rows = Array.from(table.querySelectorAll("tbody tr"), row => [
            row.querySelector("select").value, row.querySelector("input").checked,
        ]);
        input.value = JSON.stringify([table.dataset.version, rows]);
        input.dispatchEvent(new Event("input", {bubbles: true}));
    }

    function loadingSentence(loading) {
        // The previous sentence is still mounted until Gradio returns the new files.
        for (const id of ["#voice-excerpts", "#voice-comparison"]) {
            const element = document.querySelector(id);
            if (element) element.inert = loading;
        }
    }

    window.playDiffusionLines = {
        switchSentence(...args) {
            pausePlayers(excerpts);
            loadingSentence(true);
            return args;
        },
        sentenceReady() {
            loadingSentence(false);
            return [];
        },
        checkAll(value) {
            const table = currentTable();
            table?.querySelectorAll('input[type="checkbox"]').forEach(box => box.checked = value);
            sync(table);
            return [];
        },
    };

    document.addEventListener("change", event => {
        const table = event.target.closest?.("#voice-sentences .sentence-scroll");
        if (!table) return;
        if (event.target.matches("select")) {
            event.target.closest("tr").querySelector("input").checked =
                event.target.selectedOptions[0].hasAttribute("data-convert");
        }
        sync(table);
    });

    let active;
    function pressed(button, playing) {
        button.textContent = playing ? "■ Stop" : "▶ Play";
        button.setAttribute("aria-label", (playing ? "Stop" : "Play") + " sentence " + button.dataset.number);
        button.setAttribute("aria-pressed", String(playing));
    }

    function stop(pause = true) {
        if (!active) return;
        const {audio, button, frame, controller} = active;
        active = null;
        controller.abort();
        cancelAnimationFrame(frame);
        if (pause) audio.pause();
        pressed(button, false);
    }

    document.addEventListener("click", async event => {
        const button = event.target.closest?.("#voice-sentences .sentence-play");
        if (!button) return;
        const same = active?.button === button;
        stop();
        if (same) return;
        const audio = wave("#voice-source")?.querySelector("audio");
        const message = document.querySelector("#voice-sentences .sentence-status");
        if (!audio || !audio.readyState) {
            message.textContent = "The source player is still loading. Try again in a moment.";
            return;
        }
        message.textContent = "";
        const start = Number(button.dataset.start);
        const end = Number(button.dataset.end);
        const controller = new AbortController();
        const playback = {audio, button, controller};
        active = playback;
        const checkTime = () => {
            if (active !== playback) return;
            if (!button.isConnected || !button.getClientRects().length || audio.currentTime >= end) {
                stop();
                return;
            }
            playback.frame = requestAnimationFrame(checkTime);
        };
        try {
            audio.currentTime = start;
            pressed(button, true);
            await audio.play();
            if (active !== playback) return;
            audio.addEventListener("pause", () => stop(false), {signal: controller.signal});
            audio.addEventListener("timeupdate", () => {
                if (audio.currentTime >= end) stop();
            }, {signal: controller.signal});
            checkTime();
        } catch {
            if (active === playback) {
                stop();
                message.textContent = "Playback failed. Check the source player and try again.";
            }
        }
    });
    document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
    // Preserve the review position when a speaker reference or name changes.
    let recording;
    let scroll = 0;
    document.addEventListener("scroll", event => {
        if (event.target.matches?.("#voice-sentences .sentence-scroll")) {
            recording = event.target.dataset.recording;
            scroll = event.target.scrollTop;
        }
    }, true);
    new MutationObserver(records => {
        let changed = false;
        for (const record of records) {
            for (const node of record.addedNodes) {
                if (node.matches?.(".sentence-scroll") && node.dataset.recording === recording) node.scrollTop = scroll;
                if (!changed && node.nodeType === 1 &&
                    (node.matches(playerSelector) || record.target.closest?.(playerSelector))) changed = true;
            }
        }
        if (changed) bindPlayers();
    }).observe(document.body, {subtree: true, childList: true});
    bindPlayers();
}
