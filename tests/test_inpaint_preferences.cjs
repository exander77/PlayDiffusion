const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const { runInNewContext } = require("node:vm");

function loadPreferences() {
    const stored = new Map();
    const window = {};
    const script = readFileSync(join(__dirname, "../demo/browser_preferences.js"), "utf8");
    runInNewContext(`(${script})()`, {
        window, localStorage: { getItem: key => stored.get(key), setItem: (key, value) => stored.set(key, value) },
    });
    return window.playDiffusionPreferences;
}

test("change and Run events agree on the revision for each sync setting", () => {
    const prefs = loadPreferences();
    const first = ["word", {path: "/clip.wav"}, "abc:0"];
    const second = ["word", {path: "/clip.wav"}, "abc:1"];
    const revision = prefs.editRevision([...first, true]);
    const oldState = {latest: 0};
    for (const [settings, sync, expected] of [[first, true, revision], [first, false, revision + 1],
                                              [second, false, revision + 2], [first, true, revision + 3]]) {
        assert.equal(prefs.editRevision([...settings, sync]), expected);
        const args = [...structuredClone(settings), 0, oldState, sync, "old output"];
        assert.deepEqual([...prefs.renderRequest(args, settings.length)], [...settings, expected, null, sync]);
    }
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

const fields = [
    {name: "inpaint_backend", initial: "playdiffusion", choices: ["playdiffusion", "f5-tts"]},
    {name: "local_edit", initial: true}, {name: "preserve_neighbor_words", initial: true},
    {name: "audio_diagnostics", initial: false}, {name: "f5.steps", initial: 32, minimum: 1, maximum: 100},
    {name: "keep_video_sync", initial: true},
];

test("video sync defaults on and restores the user's choice only in local PlayDiffusion", () => {
    const prefs = loadPreferences();
    assert.equal(prefs.restore(fields).at(-1).value, true);
    prefs.save("keep_video_sync", false);
    for (const [backend, local, visible] of [["f5-tts", true, false], ["playdiffusion", false, false],
                                             ["playdiffusion", true, true]]) {
        prefs.save("inpaint_backend", backend);
        prefs.save("local_edit", local);
        const sync = prefs.restore(fields).at(-1);
        assert.equal(sync.value, false);
        assert.equal(sync.visible, visible);
        assert.equal(prefs.inpaintControls(backend, local, false).at(-1).visible, visible);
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
