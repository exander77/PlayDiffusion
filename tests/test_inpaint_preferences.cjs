const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const { runInNewContext } = require("node:vm");

function loadPreferences(document, stored = new Map()) {
    const window = {};
    const script = readFileSync(join(__dirname, "../demo/browser_preferences.js"), "utf8");
    runInNewContext(`(${script})()`, {
        window, document, getComputedStyle: panel => panel.style,
        localStorage: { getItem: key => stored.get(key), setItem: (key, value) => stored.set(key, value) },
    });
    return window.playDiffusionPreferences;
}

test("H3 requests require an explicit choice on each new page, shared by speech and dubbing", async () => {
    const stored = new Map();
    const dialogs = [];
    const document = {
        createElement(tag) {
            assert.equal(tag, "dialog");
            const check = {checked: false};
            const button = {disabled: true};
            return {
                check, button, setAttribute() {}, remove() {}, showModal() { dialogs.push(this); },
                querySelector(name) { return name === "input" ? check : button; },
                close(value) { this.returnValue = value; this.onclose(); },
            };
        },
        body: {append() {}},
    };
    const prefs = loadPreferences(document, stored);
    const names = ["tts_backend", "territory_confirmed"];
    const tts = () => prefs.renderRequest(["wangp", true], names);
    const dub = () => prefs.dubRequest([null, 1, 4, "wangp", true], 5);
    assert.equal(prefs.renderRequest(["dramabox", true], names)[1], false);
    assert.equal(dialogs.length, 0);
    const first = tts();
    assert.equal(dialogs.length, 1);
    dialogs[0].close("cancel");
    assert.equal((await first)[1], false);
    const second = dub();
    dialogs[1].close("confirm");
    assert.equal((await second)[4], false);
    const third = tts();
    dialogs[2].check.checked = true;
    dialogs[2].check.onchange();
    assert.equal(dialogs[2].button.disabled, false);
    dialogs[2].close("confirm");
    assert.equal((await third)[1], true);
    assert.equal((await dub())[4], true);
    assert.equal(dialogs.length, 3);
    assert.equal(stored.size, 0);
    const reload = loadPreferences(document, stored).renderRequest(["wangp", true], names);
    assert.equal(dialogs.length, 4);
    dialogs[3].close("");
    assert.equal((await reload)[1], false);
});

test("change and Run events agree on revisions when sync or speaker context changes", () => {
    const prefs = loadPreferences();
    const first = ["word", {path: "/clip.wav"}, "abc:0"];
    const second = ["word", {path: "/clip.wav"}, "abc:1"];
    const names = ["text", "audio", "first_word", "revision", "edit_order", "keep_video_sync", "reference_context"];
    const revision = prefs.editRevision([...first, true, "both"]);
    const oldState = {latest: 0};
    for (const [offset, [settings, sync, context]] of [
        [first, true, "both"], [first, true, "after"], [first, false, "after"], [second, false, "before"],
    ].entries()) {
        const expected = revision + offset;
        assert.equal(prefs.editRevision([...settings, sync, context]), expected);
        const args = [...structuredClone(settings), 0, oldState, sync, context, "old output"];
        assert.deepEqual([...prefs.renderRequest(args, names)], [...settings, expected, null, sync, context]);
    }
});

test("Voice Samples remembers its tab and ASR settings separately from Voice Conversion", () => {
    const stored = new Map();
    const prefs = loadPreferences(undefined, stored);
    const inputs = [...fields, {name: "voice.sample_reuse", initial: true},
                    {name: "voice.sample_asr", initial: "Local Whisper"}, {name: "voice.asr", initial: "Local Whisper"}];
    prefs.save("voice.sample_reuse", false);
    prefs.save("voice.sample_asr", "Qwen3-ASR-1.7B");
    for (const active of ["voice-samples", "voice-replace", "video-dub"]) {
        const document = {getElementById: id => ({style: {display: id === active ? "block" : "none"}})};
        loadPreferences(document, stored).saveMode();
        const restored = loadPreferences(undefined, stored).restore(inputs);
        assert.equal(restored[0].selected, active);
        assert.deepEqual([...restored].slice(-3), [false, "Qwen3-ASR-1.7B", "Local Whisper"]);
    }
});

test("voice requests keep their own revision and use server-side sentence state", () => {
    const prefs = loadPreferences();
    const form = [{path: "/scene.wav"}, ["one", "three"], "seed-vc"];
    prefs.save("mode", "rvc");
    assert.equal(prefs.restore(fields)[0].selected, "voice-replace");
    const voice = {name: "voice.mode", initial: "sentences", choices: ["entire", "sentences", "range"]};
    assert.equal(prefs.restore([...fields, voice]).at(-1), "entire");
    prefs.save("mode", "voice-replace");
    assert.equal(prefs.restore(fields)[0].selected, "voice-replace");
    assert.equal(prefs.restore([...fields, voice]).at(-1), "sentences");
    assert.equal(prefs.voiceRevision(form), 1);
    for (const audition of ["one", "three"]) {
        const args = [...form, audition, {}, true, 0, {latest: 0}, "old audio"];
        assert.deepEqual([...prefs.voiceRequest(args, form.length)], [...form, audition, null, null, 1, null]);
    }
    assert.equal(prefs.voiceRevision([form[0], ["one"], "seed-vc"]), 2);
    assert.equal(prefs.editRevision(form), 1);
    assert.equal(prefs.voiceRevision(form), 3);
});

test("reassigning a voice invalidates previews even when the same lines are checked", () => {
    const prefs = loadPreferences();
    const form = [{path: "/scene.wav"}, ["one", "three"], "seed-vc"];
    for (const [i, version] of ["assignment-a", "assignment-b"].entries()) {
        const args = [...form, "three", null, true, 0, null, version, "old output"];
        assert.deepEqual([...prefs.voiceRequest(args, form.length, 1)],
            [...form, "three", null, null, i + 1, null, version]);
        assert.equal(prefs.voiceRevision([...form, version]), i + 1);
    }
});

test("reference sentence boundaries are part of the voice request and preview revision", () => {
    const prefs = loadPreferences();
    const form = ["sentences", "chatterbox", ["one", "three"]];
    for (const [i, last] of [null, "two", "three"].entries()) {
        const extra = ["assignment-a", "one", last];
        const args = [...form, "three", null, true, 0, null, ...extra, "old output"];
        assert.deepEqual([...prefs.voiceRequest(args, form.length, extra.length)],
            [...form, "three", null, null, i + 1, null, ...extra]);
        assert.equal(prefs.voiceRevision([...form, ...extra]), i + 1);
    }
});

test("conversion diagnostics persist independently and toggling them keeps the preview", () => {
    const prefs = loadPreferences();
    const form = ["sentences", "seed-vc"];
    const extra = ["assignment-a", "one", null, true];
    const field = {name: "voice.diagnostics", initial: false};
    assert.equal(prefs.restore([...fields, field]).at(-1), false);
    for (const enabled of [true, false]) {
        prefs.save(field.name, enabled);
        assert.equal(prefs.restore([...fields, field]).at(-1), enabled);
        const args = [...form, "three", null, true, 0, null, ...extra, enabled, "old output"];
        assert.deepEqual([...prefs.voiceRequest(args, form.length, extra.length, true)],
            [...form, "three", null, null, 1, null, ...extra, enabled]);
    }
    // Unlike diagnostic capture, changing reference cleanup affects the voice.
    extra[3] = false;
    const request = [...form, "three", null, true, 0, null, ...extra, true, "old output"];
    assert.deepEqual([...prefs.voiceRequest(request, form.length, extra.length, true)],
        [...form, "three", null, null, 2, null, ...extra, true]);
});

test("Seed presets replace all remembered sliders and invalidate takes when changed", () => {
    const prefs = loadPreferences();
    const fields = ["steps", "similarity", "intelligibility"].map((key, index) => ({
        name: "voice." + key, initial: index ? .7 : 100, minimum: 0, maximum: index ? 1 : 100,
    }));
    prefs.voiceRevision([100, .7, .7]);
    for (const [strength, revision] of [[0, 2], [0, 2], [.7, 3]]) {
        const values = prefs.seedPreset(30, strength, 0);
        assert.deepEqual([...values], [30, strength, 0]);
        assert.deepEqual([...prefs.restore(fields)].slice(1), [...values]);
        assert.equal(prefs.voiceRevision(values), revision);
    }
});

test("Seed guidance invalidates existing takes and follows the capture toggle in requests", () => {
    const prefs = loadPreferences();
    const form = ["sentences", "seed-vc"];
    const extra = ["assignment-a", "one", null, true];
    for (const [i, options] of [[0, "auto"], [.7, "auto"], [.7, "close"]].entries()) {
        const args = [...form, "three", null, true, 0, null, ...extra, true, ...options, "old output"];
        assert.deepEqual([...prefs.voiceRequest(args, form.length, extra.length, true, options.length)],
            [...form, "three", null, null, i + 1, null, ...extra, true, ...options]);
        assert.equal(prefs.voiceRevision([...form, ...extra, ...options]), i + 1);
    }
});

test("hidden speech controls never submit a duration or sampling ratio for another model", () => {
    const prefs = loadPreferences();
    const names = ["tts_backend", "duration", "use_manual_ratio", "audio_token_syllable_ratio"];
    const request = model => [...prefs.renderRequest([model, 1.5, true, 12], names)];
    assert.deepEqual(request("playdiffusion"), ["playdiffusion", null, true, 12]);
    assert.deepEqual(request("f5-tts"), ["f5-tts", 1.5, true, null]);
    assert.deepEqual(request("firered"), ["firered", null, true, null]);
});

test("the browser submits the manual ratio only when the selected renderer uses it", () => {
    const prefs = loadPreferences();
    const names = ["use_manual_ratio", "audio_token_syllable_ratio", "inpaint_backend", "local_edit", "keep_video_sync"];
    const ratio = values => prefs.renderRequest(values, names)[1];
    assert.equal(ratio([true, 26, "playdiffusion", false, true]), 26);
    assert.equal(ratio([false, 26, "playdiffusion", true, false]), null);
    assert.equal(ratio([true, 26, "playdiffusion", true, true]), null);
    assert.equal(ratio([true, 26, "f5-tts", true, false]), null);
    const tts = ["use_manual_ratio", "audio_token_syllable_ratio"];
    assert.equal(prefs.renderRequest([false, 26, "previous output"], tts)[1], null);
    assert.equal(prefs.renderRequest([true, 15, "previous output"], tts)[1], 15);
});

test("full-recording PlayDiffusion enables neighbor preservation for a selected word or phrase", () => {
    const prefs = loadPreferences();
    prefs.save("audio_diagnostics", true);
    for (const [firstWord, selected] of [[null, false], ["abc:0", true], [null, false]]) {
        const [, , , diagnostics, neighbors] = prefs.inpaintControls("playdiffusion", false, true, firstWord);
        assert.equal(neighbors.interactive, selected);
        assert.equal("value" in neighbors, false);
        assert.equal(diagnostics.interactive, false);
        assert.equal(diagnostics.value, false);
    }
});

test("full-recording controls follow checked and inline selections, excluding literal brackets", () => {
    const prefs = loadPreferences();
    const enabled = (added, text) => prefs.inpaintControls("playdiffusion", false, false, null, added, text)[4].interactive;
    assert.equal(enabled(["abc:1|abc:4"], ""), true);
    assert.equal(enabled([], "one [two three]"), true);
    assert.equal(enabled([], "\\[Music\\] and [two]"), true);
    assert.equal(enabled([], "\\[Music\\]"), false);
    assert.equal(enabled([], ""), false);
});

test("changing only the checked selections invalidates the render revision", () => {
    const prefs = loadPreferences();
    const names = ["text", "revision", "edit_order", "added_selections"];
    const checked = ["abc:1|abc:4"];
    for (const [index, added] of [[], checked, [], checked].entries()) {
        const request = prefs.renderRequest(["[first]", 0, null, added], names);
        assert.equal(request[1], index + 1);
        assert.equal(request[1], prefs.editRevision(["[first]", [...added]]));
        assert.deepEqual(request[3], added);
    }
});

test("moving pending words to the checked list keeps an immediate Run current", () => {
    const prefs = loadPreferences();
    const names = ["text", "first_word", "last_word", "added_selections"];
    const pending = ["[one]", "k:3", "k:4", ["k:0|k:0"]];
    const saved = ["[one]", null, null, ["k:0|k:0", "k:3|k:4"]];
    const request = values => prefs.renderRequest([...values, 0, null], [...names, "revision", "edit_order"]);
    assert.equal(prefs.editRevision([...pending, 0], names), 1);
    assert.equal(request(pending).at(-2), 1);
    assert.equal(prefs.editRevision([...saved, 1], names), 1);
    assert.equal(request(saved).at(-2), 1);
    assert.equal(request(["[one]", "k:0", null, saved[3]]).at(-2), 1);
    assert.equal(request(["[one]", null, null, ["k:3|k:4"]]).at(-2), 2);
    assert.equal(request(["one", null, null, ["k:3|k:4"]]).at(-2), 3);
});

const workers = ["cosyvoice-tts", "cosyvoice-rl", "qwen-tts", "firered-instruct", "voicecraft"];
const fields = [
    {name: "inpaint_backend", initial: "playdiffusion", choices: ["playdiffusion", "f5-tts", ...workers]},
    {name: "local_edit", initial: true}, {name: "preserve_neighbor_words", initial: true},
    {name: "audio_diagnostics", initial: false}, {name: "f5.steps", initial: 32, minimum: 1, maximum: 100},
    {name: "keep_video_sync", initial: true},
    {name: "reference_context", initial: "both", choices: ["both", "before", "after"]},
];

test("optional workers restore timed edits even after disabling local PlayDiffusion", () => {
    const prefs = loadPreferences();
    prefs.save("local_edit", false);
    for (const key of workers) {
        prefs.save("inpaint_backend", key);
        const [, backend, , neighbors, diagnostics, , sync, context] = prefs.restore(fields);
        assert.equal(backend, key);
        assert.ok(neighbors.interactive && diagnostics.interactive && context.visible);
        assert.equal(sync.visible, false);
        const [pd, f5, local] = prefs.inpaintControls(key, false, false);
        assert.ok(!pd.visible && !f5.visible && !local.visible);
        const names = ["inpaint_backend", "use_manual_ratio", "audio_token_syllable_ratio"];
        assert.equal(prefs.renderRequest([key, true, 30], names)[2], null);
    }
});

test("video sync defaults on and restores the user's choice only in local PlayDiffusion", () => {
    const prefs = loadPreferences();
    assert.equal(prefs.restore(fields).at(-2).value, true);
    prefs.save("keep_video_sync", false);
    for (const [backend, local, visible] of [["f5-tts", true, false], ["playdiffusion", false, false],
                                             ["playdiffusion", true, true]]) {
        prefs.save("inpaint_backend", backend);
        prefs.save("local_edit", local);
        const sync = prefs.restore(fields).at(-2);
        assert.equal(sync.value, false);
        assert.equal(sync.visible, visible);
        assert.equal(prefs.inpaintControls(backend, local, false).at(-2).visible, visible);
    }
});

test("speaker context is restored for both local editors", () => {
    const prefs = loadPreferences();
    const names = ["inpaint_backend", "local_edit", "reference_context"];
    assert.equal(prefs.renderRequest(["playdiffusion", false, "after"], names)[2], "both");
    assert.equal(prefs.renderRequest(["f5-tts", false, "after"], names)[2], "after");
    assert.equal(prefs.restore(fields).at(-1).value, "both");
    prefs.save("reference_context", "unknown");
    assert.equal(prefs.restore(fields).at(-1).value, "both");
    prefs.save("reference_context", "after");
    for (const [backend, local, visible] of [["f5-tts", false, true], ["playdiffusion", false, false],
                                             ["playdiffusion", true, true]]) {
        prefs.save("inpaint_backend", backend);
        prefs.save("local_edit", local);
        const restored = prefs.restore(fields).at(-1);
        assert.equal(restored.value, "after");
        assert.equal(restored.visible, visible);
        assert.equal(prefs.inpaintControls(backend, local, false).at(-1).visible, visible);
    }
});

test("obsolete or fractional slider values fall back to their defaults", () => {
    const prefs = loadPreferences();
    for (const name of ["inpaint", "tts"]) {
        const temp = {name: name + ".temperature", initial: 1, minimum: 0, maximum: 1, step: 0.1};
        const topk = {name: name + ".topk", initial: 25, minimum: 1, maximum: 100, step: 1};
        const restored = () => [...prefs.restore([...fields, temp, topk])].slice(-2);
        prefs.save(temp.name, 5);
        prefs.save(topk.name, 1000);
        assert.deepEqual(restored(), [1, 25]);
        prefs.save(temp.name, 0.3);
        prefs.save(topk.name, 2.5);
        assert.deepEqual(restored(), [0.3, 25]);
        prefs.save(topk.name, 100);
        assert.deepEqual(restored(), [0.3, 100]);
    }
});

test("F5 keeps local diagnostics and neighbor controls available when full-recording PlayDiffusion is saved", () => {
    const prefs = loadPreferences();
    prefs.save("inpaint_backend", "f5-tts");
    prefs.save("local_edit", false);
    prefs.save("preserve_neighbor_words", false);
    prefs.save("audio_diagnostics", true);
    prefs.save("f5.steps", 42);
    const [, backend, local, neighbors, diagnostics, steps] = prefs.restore(fields);
    assert.equal(backend, "f5-tts");
    assert.equal(local, false);
    assert.equal(neighbors.interactive, true);
    assert.equal(neighbors.value, false);
    assert.equal(diagnostics.value, true);
    assert.equal(steps, 42);
    const [pd, f5, localOption, capture] = prefs.inpaintControls(backend, local, true);
    assert.equal(pd.visible, false);
    assert.equal(f5.visible, true);
    assert.equal(localOption.visible, false);
    assert.equal(capture.interactive, true);
    const restored = prefs.inpaintControls("playdiffusion", local, true);
    assert.equal(restored[0].visible, true);
    assert.equal(restored[3].interactive, false);
});
