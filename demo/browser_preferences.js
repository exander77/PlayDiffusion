() => {
    const prefix = "playdiffusion.preferences.v1.";
    const modes = ["inpaint", "tts", "voice-samples", "voice-replace", "video-dub"];
    let lastVoice;
    let voiceRevision = 0;
    let lastEdit;
    let editRevision = 0;
    // This acknowledgement only lasts for this page. Never restore it with model settings.
    let h3Confirmed = false;
    let h3Dialog;

    function confirmH3() {
        if (h3Confirmed) return Promise.resolve(true);
        if (h3Dialog) return h3Dialog;
        const dialog = document.createElement("dialog");
        dialog.id = "wangp-permission";
        dialog.setAttribute("aria-labelledby", "wangp-permission-heading");
        dialog.innerHTML = `
            <form method="dialog">
              <h2 id="wangp-permission-heading">Before downloading MiniMax H3</h2>
              <p>The published license excludes the <strong>European Union, United Kingdom,
                United States and South Korea</strong>. These restrictions also apply to hosted
                services and use of the output.</p>
              <p>When you generate audio, WanGP will automatically download missing files on the
                configured worker. The main checkpoint alone is about 21 GB (INT8) or 40 GB (BF16).
                Allow extra space for the text encoder and other dependencies.</p>
              <p><a href="https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE"
                    target="_blank" rel="noopener noreferrer">Read the MiniMax H3 license</a></p>
              <label><input type="checkbox"> I confirm that I am outside the excluded territories,
                that the deployment and use are outside them, and that I agree to the license.</label>
              <div><button value="cancel" autofocus>Cancel</button>
                <button value="confirm" disabled>Confirm and generate</button></div>
            </form>`;
        const check = dialog.querySelector("input");
        const approve = dialog.querySelector('button[value="confirm"]');
        check.onchange = () => { approve.disabled = !check.checked; };
        document.body.append(dialog);
        h3Dialog = new Promise(resolve => {
            dialog.onclose = () => {
                h3Confirmed = check.checked && dialog.returnValue === "confirm";
                dialog.remove();
                h3Dialog = null;
                resolve(h3Confirmed);
            };
            dialog.showModal();
        });
        return h3Dialog;
    }

    function read(name) {
        try {
            return JSON.parse(localStorage.getItem(prefix + name));
        } catch {
            return null;
        }
    }

    function save(name, value) {
        try {
            localStorage.setItem(prefix + name, JSON.stringify(value));
        } catch {
            // Browser storage can be disabled or full. The controls still work.
        }
        return [];
    }

    function savedValue(field) {
        const value = read(field.name);
        if (typeof value !== typeof field.initial) return field.initial;
        if (field.choices && !field.choices.includes(value)) return field.initial;
        if (typeof value === "number") {
            if (!Number.isFinite(value) || value < field.minimum || value > field.maximum) return field.initial;
            if (field.step) {
                const steps = (value - field.minimum) / field.step;
                if (Math.abs(steps - Math.round(steps)) > 1e-8) return field.initial;
            }
        }
        return value;
    }

    function diagnostics(enabled, current) {
        const saved = read("audio_diagnostics");
        return {__type__: "update", interactive: enabled,
                value: enabled && (typeof saved === "boolean" ? saved : current)};
    }

    window.playDiffusionPreferences = {
        save, diagnostics, confirmH3,
        async dubRequest(args, count) {
            const values = args.slice(0, count);
            values[count - 1] = values[3] === "wangp" && await confirmH3();
            return values;
        },
        seedPreset(steps, similarity, intelligibility) {
            // Updating a slider from a button skips its input event.
            save("voice.steps", steps);
            save("voice.similarity", similarity);
            save("voice.intelligibility", intelligibility);
            return [steps, similarity, intelligibility];
        },
        voiceRevision(values) {
            const signature = JSON.stringify(values);
            if (signature !== lastVoice) {
                lastVoice = signature;
                voiceRevision += 1;
            }
            return voiceRevision;
        },
        voiceRequest(args, count, extraCount = 0, includeDiagnostics = false, optionCount = 0) {
            const form = args.slice(0, count);
            const extras = args.slice(count + 5, count + 5 + extraCount);
            const start = count + 5 + extraCount + Number(includeDiagnostics);
            const options = args.slice(start, start + optionCount);
            // The sentence index and preview flag live in server-side State.
            const request = [...form, args[count], null, null, this.voiceRevision([...form, ...extras, ...options]), null, ...extras];
            // Toggling capture must not discard a take the listener just approved.
            if (includeDiagnostics) request.push(args[count + 5 + extraCount]);
            return [...request, ...options];
        },
        editRevision(values, names = []) {
            // Clicking Add transfers the current selection to the checked
            // list. A Run already in flight still represents the same edit.
            const first = names.indexOf("first_word");
            const last = names.indexOf("last_word");
            const added = names.indexOf("added_selections");
            if (first >= 0 && last >= 0 && added >= 0) {
                values = values.slice(0, names.length);
                const ranges = new Set(values[added] || []);
                if (values[first] != null) {
                    ranges.add(values[first] + "|" + (values[last] ?? values[first]));
                }
                values[first] = values[last] = null;
                values[added] = [...ranges].sort();
            }
            const signature = JSON.stringify(values);
            if (signature !== lastEdit) {
                lastEdit = signature;
                editRevision += 1;
            }
            return editRevision;
        },
        renderRequest(args, names) {
            const data = Object.fromEntries(names.map((name, i) => [name, args[i]]));
            if ("revision" in data) {
                const form = names.filter(name => name !== "revision" && name !== "edit_order");
                data.revision = this.editRevision(form.map(name => data[name]), form);
                data.edit_order = null;
            }
            // Gradio validates Number inputs even when the editor ignores them.
            if (!data.use_manual_ratio || (data.inpaint_backend && data.inpaint_backend !== "playdiffusion")
                    || (data.local_edit && data.keep_video_sync)
                    || (data.tts_backend && data.tts_backend !== "playdiffusion")) {
                data.audio_token_syllable_ratio = null;
            }
            if (data.tts_backend && data.tts_backend !== "f5-tts") data.duration = null;
            if ("territory_confirmed" in data) {
                data.territory_confirmed = false;
                if (data.tts_backend === "wangp") {
                    return confirmH3().then(confirmed => {
                        data.territory_confirmed = confirmed;
                        return names.map(name => data[name]);
                    });
                }
            }
            if (data.inpaint_backend === "playdiffusion" && !data.local_edit) data.reference_context = "both";
            return names.map(name => data[name]);
        },
        inpaintControls(model, local, current, firstWord, added, desired) {
            const f5 = model === "f5-tts";
            const pd = model === "playdiffusion";
            const enabled = !pd || local;
            const selected = firstWord != null || added?.length > 0 || /(?:^|[^\\])(?:\\\\)*\[/.test(desired || "");
            const visibility = visible => ({__type__: "update", visible});
            return [visibility(pd), visibility(f5), visibility(pd), diagnostics(enabled, current),
                    {__type__: "update", interactive: enabled || selected}, visibility(pd && local),
                    visibility(enabled)];
        },
        restore(fields) {
            const previousMode = read("mode");
            const mode = previousMode === "rvc" ? "voice-replace" : previousMode;
            const values = fields.map(savedValue);
            const voiceMode = fields.findIndex(field => field.name === "voice.mode");
            if (previousMode === "rvc" && voiceMode >= 0) values[voiceMode] = "entire";
            const local = values[fields.findIndex(field => field.name === "local_edit")];
            const backend = values[fields.findIndex(field => field.name === "inpaint_backend")];
            const localControls = local || backend !== "playdiffusion";
            const index = fields.findIndex(field => field.name === "audio_diagnostics");
            values[index] = diagnostics(localControls, values[index]);
            const neighbors = fields.findIndex(field => field.name === "preserve_neighbor_words");
            values[neighbors] = {__type__: "update", value: values[neighbors], interactive: localControls};
            const sync = fields.findIndex(field => field.name === "keep_video_sync");
            values[sync] = {__type__: "update", value: values[sync], visible: backend === "playdiffusion" && local};
            const context = fields.findIndex(field => field.name === "reference_context");
            values[context] = {__type__: "update", value: values[context], visible: localControls};
            return [{__type__: "update", selected: modes.includes(mode) ? mode : "inpaint"}, ...values];
        },
        saveMode() {
            // Gradio also renders overflow tabs on narrow screens. Their
            // panel IDs stay the same whichever button selected them.
            const mode = modes.find(id => {
                const panel = document.getElementById(id);
                return panel && getComputedStyle(panel).display !== "none";
            });
            return mode ? save("mode", mode) : [];
        },
    };
}
