() => {
    const prefix = "playdiffusion.preferences.v1.";
    const modes = ["inpaint", "tts", "rvc"];
    let lastEdit;
    let editRevision = 0;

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
        if (typeof value === "number" && (!Number.isFinite(value) ||
            value < field.minimum || value > field.maximum)) return field.initial;
        return value;
    }

    function diagnostics(enabled, current) {
        const saved = read("audio_diagnostics");
        return {__type__: "update", interactive: enabled,
                value: enabled && (typeof saved === "boolean" ? saved : current)};
    }

    window.playDiffusionPreferences = {
        save, diagnostics,
        editRevision(values) {
            const signature = JSON.stringify(values);
            if (signature !== lastEdit) {
                lastEdit = signature;
                editRevision += 1;
            }
            return editRevision;
        },
        inpaintControls(model, local, current, firstWord) {
            const f5 = model === "f5-tts";
            const enabled = f5 || local;
            const visibility = visible => ({__type__: "update", visible});
            return [visibility(!f5), visibility(f5), visibility(!f5), diagnostics(enabled, current),
                    {__type__: "update", interactive: enabled || firstWord != null}];
        },
        restore(fields) {
            const mode = read("mode");
            const values = fields.map(savedValue);
            const local = values[fields.findIndex(field => field.name === "local_edit")];
            const backend = values[fields.findIndex(field => field.name === "inpaint_backend")];
            const localControls = local || backend === "f5-tts";
            const index = fields.findIndex(field => field.name === "audio_diagnostics");
            values[index] = diagnostics(localControls, values[index]);
            const neighbors = fields.findIndex(field => field.name === "preserve_neighbor_words");
            values[neighbors] = {__type__: "update", value: values[neighbors], interactive: localControls};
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
