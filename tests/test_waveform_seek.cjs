const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const { runInNewContext } = require("node:vm");

test("a second WaveSurfer decode can reset the same media URL after the first seek", () => {
    const audio = { currentTime: 0, duration: 285, paused: true, readyState: 4,
                    src: "blob:rendered", currentSrc: "blob:rendered" };
    const marker = run => ({ dataset: { waveMarks: JSON.stringify({
        run, ranges: [[155.9, 156.92, 155.9, 156.9]], durations: [285, 285],
    }) } });
    let node = marker("first");
    let channel = {};
    let draw;
    const listeners = {};
    const wrapper = { clientWidth: 5700, querySelector: () => channel, querySelectorAll: () => [] };
    const root = { addEventListener() {}, querySelector: s => s === "audio" ? audio : wrapper };
    const document = {
        body: {},
        querySelector(selector) {
            if (selector.startsWith("#edit-wave-marks")) return node;
            if (selector.startsWith("#edit-output-audio")) return { shadowRoot: root };
            return null;
        },
        addEventListener(name, fn) { listeners[name] = fn; },
    };
    const script = readFileSync(join(__dirname, "../demo/waveform_marks.js"), "utf8");
    runInNewContext(`(${script})()`, {
        document, MutationObserver: class { observe() {} },
        requestAnimationFrame(fn) { draw = fn; },
    });

    draw();
    assert.equal(audio.currentTime, 150.9);
    // Gradio's second ready handler calls stop() and rebuilds the channel.
    audio.currentTime = 0;
    channel = {};
    draw();
    assert.equal(audio.currentTime, 150.9);

    // Rewinding intentionally and then resizing also rebuilds the channel.
    listeners.click({ target: { closest: s => s.includes("button.rewind") || s === "#edit-output-audio" } });
    audio.currentTime = 0;
    channel = {};
    draw();
    assert.equal(audio.currentTime, 0);

    node = marker("next render");
    draw();
    assert.equal(audio.currentTime, 150.9);
});
