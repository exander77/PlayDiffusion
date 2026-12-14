() => {
    const table = () => document.querySelector("#dub-lines .sentence-scroll");
    const rows = () => Array.from(table()?.querySelectorAll("tbody tr") ?? []);
    const box = row => row.querySelector("input");
    const speaker = row => row.querySelector("select").value;
    function countSelection(all = rows()) {
        let count = 0;
        let uncertain = 0;
        const totals = new Map();
        for (const row of all) {
            const input = box(row);
            const key = speaker(row);
            if (key === "Uncertain") uncertain++;
            if (input.disabled) continue;
            const tally = totals.get(key) || {selected: 0, lines: 0};
            tally.lines++;
            if (input.checked) {
                count++;
                tally.selected++;
            }
            totals.set(key, tally);
        }
        const output = document.querySelector("#dub-count");
        if (output) output.textContent = count + " of " + all.length + " lines selected";
        const unassigned = document.querySelector("#dub-unassigned");
        if (unassigned) unassigned.textContent = uncertain ?
            uncertain + " uncertain " + (uncertain === 1 ? "line" : "lines") + " will keep original audio." : "";
        for (const label of document.querySelectorAll("[data-dub-speaker]")) {
            const tally = totals.get(label.dataset.dubSpeaker) || {selected: 0, lines: 0};
            label.textContent = tally.selected + " of " + tally.lines + " lines selected";
        }
    }
    // Some browsers play the picture of an ALAC MP4 silently. In that case
    // use the cached edit for playback without muxing a second full movie.
    function previewSoundtrack(video, wav, codec) {
        const audio = video.parentElement.querySelector?.("audio");
        if (!audio) return;
        const note = audio.nextElementSibling;
        const tag = {alac: "alac", ac3: "ac-3", eac3: "ec-3", opus: "opus"}[codec];
        const useWav = wav?.url && tag && !video.canPlayType(`audio/mp4; codecs="${tag}"`);
        audio.pause();
        note.hidden = !useWav;
        video.onplaying = video.onpause = video.onwaiting = video.onseeking = video.onended = null;
        video.ontimeupdate = video.onvolumechange = video.onratechange = null;
        if (!useWav) {
            audio.removeAttribute("src");
            audio.load();
            return;
        }
        audio.src = wav.url;
        const sync = () => {
            if (Math.abs(audio.currentTime - video.currentTime) > .08) audio.currentTime = video.currentTime;
            audio.volume = video.volume;
            audio.muted = video.muted;
            audio.playbackRate = video.playbackRate;
        };
        video.onvolumechange = video.onratechange = video.ontimeupdate = sync;
        video.onseeking = video.onwaiting = video.onpause = video.onended = () => audio.pause();
        video.onplaying = () => {
            sync();
            audio.play().catch(error => {
                if (error.name !== "AbortError") video.nextElementSibling.hidden = false;
            });
        };
    }

    window.playDiffusionDubbing = {
        preview(id, file, wav, codec, originalCodec) {
            const video = document.querySelector(`#${id} video`);
            if (!video) return [];
            const url = (Array.isArray(file) ? file[0] : file)?.url;
            const warning = video.nextElementSibling;
            video.pause();
            previewSoundtrack(video, url && wav, codec === "original" ? originalCodec : codec);
            // Voice Conversion also passes a fallback WAV. Only Inpaint
            // should seek to the edit marks from its waveform.
            video.onloadedmetadata = id === "edit-result-preview" && url && wav ? () => {
                const data = document.querySelector("#edit-wave-marks [data-wave-marks]")?.dataset.waveMarks;
                const firstEdit = data && JSON.parse(data).ranges[0]?.[2];
                if (firstEdit > 5) video.currentTime = Math.min(firstEdit - 5, video.duration);
            } : null;
            video.parentElement.hidden = !url;
            if (warning) warning.hidden = true;
            video.onerror = () => {
                video.parentElement.querySelector?.("audio")?.pause();
                if (warning && video.hasAttribute("src")) warning.hidden = false;
            };
            if (url) video.src = url;
            else {
                video.removeAttribute("src");
                video.load();
            }
            return [];
        },
        select(action, key = null) {
            const all = rows();
            const only = action === "only";
            if (only && !all.some(row => !box(row).disabled && speaker(row) === key)) return [];
            for (const row of all) {
                if (!only && key !== null && speaker(row) !== key) continue;
                const input = box(row);
                const checked = only ? speaker(row) === key : action === "invert" ? !input.checked : action === true;
                input.checked = !input.disabled && checked;
            }
            countSelection(all);
            return [];
        },
        // The table is read at click time, including the last field still in focus.
        async request(args, offset, keys, action) {
            const values = args.slice(0, offset + keys.length * 7);
            const lines = rows().map(row => [row.dataset.id, speaker(row),
                row.querySelector("textarea").value, box(row).checked]);
            values[2] = JSON.stringify([table()?.dataset.version, lines]);
            const generating = action === "generate" || action === "redo" || action === "build";
            const backup = values[offset - 2];
            const h3 = lines.some(([id, name, , selected]) => {
                if (!selected || (action === "redo" && values[3] !== id) || !keys.includes(name)) return false;
                const model = values[offset + keys.indexOf(name) * 7 + 1];
                return model === "wangp" || (model === "cineforge" && backup === "wangp");
            });
            values[offset - 1] = generating && h3 ?
                (await window.playDiffusionPreferences.confirmH3() ? "confirmed" : "cancel") : "";
            if (generating || action === "export") {
                document.querySelector("#dub-report")?.scrollIntoView?.({block: "center"});
            }
            return values;
        },
    };

    document.addEventListener("input", ({target}) => {
        if (target.matches?.("#dub-lines textarea")) {
            const input = box(target.closest("tr"));
            if (!input.disabled && !input.checked) {
                input.checked = true;
                countSelection();
            }
        }
        // Display names are editable. The option value remains the stable speaker ID.
        const card = target.closest?.("#dub-speakers [id^='dub-name-']");
        if (card && target.matches("input,textarea")) {
            const index = Number(card.id.slice("dub-name-".length));
            for (const row of rows()) {
                const option = row.querySelector("select").options[index];
                if (option) option.textContent = target.value.trim() || option.value;
            }
        }
    });
    document.addEventListener("change", ({target}) => {
        if (target.matches?.("#dub-lines input")) countSelection();
        if (!target.matches?.("#dub-lines select")) return;
        const input = box(target.closest("tr"));
        // A newly assigned line starts selected. Moving between known speakers
        // preserves any explicit choice to keep the original performance.
        const uncertain = target.value === "Uncertain";
        if (uncertain || input.disabled) input.checked = !uncertain;
        input.disabled = uncertain;
        countSelection();
    });
}
