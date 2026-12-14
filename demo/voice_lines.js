() => {
    // All sentence edits travel together. The server validates the version and
    // speaker names, and owns the corresponding times and reference files.
    const currentTable = () => document.querySelector("#voice-sentences .sentence-scroll");
    const excerpts = ["#voice-original", "#voice-default-preview", "#voice-preview"];
    const players = ["#voice-source", "#sample-audio", "#sample-preview", ".sample-voice-preview", "#dub-track",
        ...excerpts, "#voice-default-output", "#voice-output"];
    const playerSelector = players.join(",");
    const wave = id => document.querySelector(`${id} #waveform > div`)?.shadowRoot;
    const waveHosts = selectors => document.querySelectorAll(selectors.map(s => `${s} #waveform > div`).join(","));

    function pausePlayers(selectors, except) {
        for (const host of waveHosts(selectors)) {
            const audio = host.shadowRoot?.querySelector("audio");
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
        for (const host of waveHosts(players)) host.shadowRoot?.addEventListener("play", onPlay, true);
    }

    function sync(table) {
        if (!table) return;
        const sample = table.dataset.sample === "true";
        const id = sample ? "#sample-line-values" : "#voice-line-values";
        const input = document.querySelector(`${id} textarea, ${id} input`);
        if (!input) return;
        const people = new Set();
        let count = 0, seconds = 0;
        const rows = Array.from(table.querySelectorAll("tbody tr"), row => {
            const speaker = row.querySelector("select").value;
            const checked = row.querySelector("input").checked && !(sample && speaker === "Uncertain");
            if (sample && checked) {
                people.add(speaker);
                count++;
                seconds += Number(row.dataset.seconds);
            }
            return [speaker, checked];
        });
        if (sample) {
            document.querySelector("#sample-sentences .sample-count").textContent =
                `${count} ${count === 1 ? "line" : "lines"} selected · ${seconds.toFixed(2)} s · ` +
                `${people.size} ${people.size === 1 ? "speaker" : "speakers"}`;
        }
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
        selectSamples(action, speaker) {
            // Read the live labels so manual speaker corrections take effect immediately.
            const table = document.querySelector("#sample-sentences .sentence-scroll");
            if (!table) return [];
            let changed = false;
            for (const row of table.querySelectorAll("tbody tr")) {
                const box = row.querySelector("input");
                const name = row.querySelector("select").value;
                let checked = box.checked;
                if (box.disabled || name === "Uncertain") checked = false;
                else if (action === "all" || action === "none") checked = action === "all";
                else if (action === "invert") checked = !checked;
                else if (name === speaker && (action === "speaker" || action === "remove-speaker")) {
                    checked = action === "speaker";
                }
                if (box.checked !== checked) {
                    box.checked = checked;
                    changed = true;
                }
            }
            if (changed) sync(table);
            return [];
        },
    };

    document.addEventListener("change", event => {
        const table = event.target.closest?.("#voice-sentences .sentence-scroll, #sample-sentences .sentence-scroll");
        if (!table) return;
        if (event.target.matches("select")) {
            const input = event.target.closest("tr").querySelector("input");
            if (table.dataset.sample === "true") {
                input.checked = false;
                input.disabled = event.target.value === "Uncertain";
                input.title = input.disabled ? "Assign a speaker first" : "";
            } else {
                input.checked = event.target.selectedOptions[0].hasAttribute("data-convert");
            }
        }
        sync(table);
    });

    let active;
    function pressed(button, playing) {
        button.textContent = playing ? "■ Stop" : "▶ Play";
        const kind = button.dataset.sample === "true" ? "reference sentence" : "sentence";
        button.setAttribute("aria-label", `${playing ? "Stop" : "Play"} ${kind} ${button.dataset.number}`);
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
        const button = event.target.closest?.(
            "#voice-sentences .sentence-play, #sample-sentences .sentence-play, #dub-lines .sentence-play");
        if (!button) return;
        const same = active?.button === button;
        stop();
        if (same) return;
        const [table, player] = button.dataset.sample === "true" ? ["#sample-sentences", "#sample-audio"] :
            button.dataset.dub === "true" ? ["#dub-lines", "#dub-track"] : ["#voice-sentences", "#voice-source"];
        const audio = wave(player)?.querySelector("audio");
        const message = document.querySelector(table + " .sentence-status");
        if (!audio || !audio.readyState) {
            message.textContent = "The recording is still loading. Try again in a moment.";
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
                message.textContent = "Playback failed. Check the recording and try again.";
            }
        }
    });
    document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
    // Preserve the review position when a speaker reference or name changes.
    const positions = new Map();
    const tableSelector = "#voice-sentences, #sample-sentences, #dub-lines";
    document.addEventListener("scroll", event => {
        const table = event.target;
        if (!table.matches?.(".sentence-scroll")) return;
        const id = table.closest(tableSelector)?.id;
        if (id) positions.set(id, {recording: table.dataset.recording, scroll: table.scrollTop});
    }, true);
    new MutationObserver(records => {
        let changed = false;
        for (const record of records) {
            for (const node of record.addedNodes) {
                if (node.matches?.(".sentence-scroll")) {
                    const saved = positions.get(node.closest(tableSelector)?.id);
                    if (saved && saved.recording === node.dataset.recording) node.scrollTop = saved.scroll;
                }
                if (!changed && node.nodeType === 1 &&
                    (node.matches(playerSelector) || record.target.closest?.(playerSelector) ||
                     node.querySelector?.(playerSelector))) changed = true;
            }
        }
        if (changed) bindPlayers();
    }).observe(document.body, {subtree: true, childList: true});
    bindPlayers();
}
