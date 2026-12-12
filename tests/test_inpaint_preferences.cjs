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

test("change and Run events for the same edit share a revision", () => {
    const prefs = loadPreferences();
    const first = ["word", {path: "/clip.wav"}, "abc:0"];
    const second = ["word", {path: "/clip.wav"}, "abc:1"];
    const revision = prefs.editRevision(first);
    assert.equal(prefs.editRevision(structuredClone(first)), revision);
    assert.equal(prefs.editRevision(second), revision + 1);
    assert.equal(prefs.editRevision(first), revision + 2);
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

test("F5 keeps local diagnostics and neighbor controls available when full-recording PlayDiffusion is saved", () => {
    const prefs = loadPreferences();
    const fields = [
        {name: "inpaint_backend", initial: "playdiffusion", choices: ["playdiffusion", "f5-tts"]},
        {name: "local_edit", initial: true}, {name: "preserve_neighbor_words", initial: true},
        {name: "audio_diagnostics", initial: false}, {name: "f5.steps", initial: 32, minimum: 1, maximum: 100},
    ];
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
