const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const {test} = require("node:test");
const {runInNewContext} = require("node:vm");

function player() {
    const audio = new EventTarget();
    Object.assign(audio, {
        readyState: 4, paused: true, currentTime: 0,
        async play() { this.paused = false; this.dispatchEvent(new Event("play")); },
        pause() { this.paused = true; this.dispatchEvent(new Event("pause")); },
    });
    return audio;
}

function editor() {
    const handlers = {};
    let frame, onMutation;
    const window = {};
    const playback = {"#voice-excerpts": {}, "#voice-comparison": {}};
    const players = Object.fromEntries(["source", "original", "preview", "default-preview",
        "output", "default-output", "target"].map(id => [id, player()]));
    const audio = players.source;
    const input = new EventTarget();
    const rows = ["Speaker 1", "Speaker 2"].map((value, i) => {
        const box = {checked: false};
        const select = {
            value, matches: type => type === "select", selectedOptions: [{hasAttribute: () => i === 1}],
            closest: selector => selector === "tr" ? row : table,
        };
        const row = {box, select, querySelector: type => type === "input" ? box : select};
        return row;
    });
    const table = {
        dataset: {version: "current"},
        querySelectorAll: type => type === "tbody tr" ? rows : rows.map(row => row.box),
    };
    const document = {
        addEventListener(name, fn) { handlers[name] = fn; },
        querySelector(selector) {
            if (selector in playback) return playback[selector];
            if (selector.endsWith("#waveform > div")) {
                const player = players[selector.split(" ")[0].slice("#voice-".length)];
                if (!player) return null;
                return {shadowRoot: {
                    querySelector: () => player,
                    addEventListener(name, fn, capture) {
                        assert.ok(capture);
                        player.addEventListener(name, fn, capture);
                    },
                }};
            }
            if (selector.startsWith("#voice-line-values")) return input;
            if (selector.endsWith(".sentence-status")) return {};
            return table;
        },
    };
    const script = readFileSync(join(__dirname, "../demo/voice_lines.js"), "utf8");
    runInNewContext(`(${script})()`, {
        window, document, AbortController, Event,
        MutationObserver: class { constructor(cb) { onMutation = cb; } observe() {} },
        requestAnimationFrame(fn) { frame = fn; }, cancelAnimationFrame() { frame = null; },
    });
    return {handlers, audio, players, playback, onMutation, input, rows, app: window.playDiffusionLines, tick: () => frame()};
}

test("sentence edits submit all rows and only enable the chosen speaker's active reference", () => {
    const {handlers, input, rows, app} = editor();
    let changes = 0;
    input.addEventListener("input", () => changes++);
    handlers.change({target: rows[1].select});
    assert.deepEqual(JSON.parse(input.value), ["current", [["Speaker 1", false], ["Speaker 2", true]]]);
    app.checkAll(true);
    rows[0].select.value = "Uncertain";
    handlers.change({target: rows[0].select});
    assert.deepEqual(JSON.parse(input.value)[1], [["Uncertain", false], ["Speaker 2", true]]);
    app.checkAll(false);
    assert.deepEqual(JSON.parse(input.value)[1], [["Uncertain", false], ["Speaker 2", false]]);
    assert.equal(changes, 4);
});

test("play switches to the correct sentence, stops at its end, and handles manual stop", async () => {
    const {handlers, tick, audio} = editor();
    const button = number => ({
        dataset: {start: number + .1, end: number + .7, number}, isConnected: true,
        getClientRects() { return [1]; }, setAttribute(key, value) { this[key] = value; }, closest() { return this; },
    });
    const a = button(1), b = button(2);
    await handlers.click({target: a});
    assert.equal(audio.currentTime, 1.1);
    assert.equal(a["aria-label"], "Stop sentence 1");
    await handlers.click({target: b});
    assert.equal(a["aria-label"], "Play sentence 1");
    assert.equal(audio.currentTime, 2.1);
    assert.equal(audio.paused, false);
    audio.currentTime = 2.7;
    tick();
    assert.equal(audio.paused, true);
    assert.equal(b["aria-label"], "Play sentence 2");
    await handlers.click({target: a});
    await handlers.click({target: a});
    assert.equal(audio.paused, true);
});

test("source sentences and both takes pause one another without seeking or touching unrelated audio", async () => {
    const {handlers, players} = editor();
    const button = {
        dataset: {start: 1.1, end: 1.7, number: 1}, isConnected: true,
        getClientRects() { return [1]; }, setAttribute(key, value) { this[key] = value; }, closest() { return this; },
    };
    await players.target.play();
    await players.output.play();
    players.output.currentTime = 3.2;
    await handlers.click({target: button});
    assert.equal(players.output.paused, true);
    assert.equal(players.output.currentTime, 3.2);
    let previous = players.source;
    for (const id of ["original", "default-preview", "preview", "default-output", "output"]) {
        await players[id].play();
        assert.equal(previous.paused, true);
        assert.equal(players[id].paused, false);
        previous = players[id];
    }
    assert.equal(button["aria-label"], "Play sentence 1");
    assert.equal(players.target.paused, false);
});

test("sentence changes pause only excerpts and new waveforms still participate", async () => {
    const {players, playback, app, onMutation} = editor();
    players["default-preview"] = player();
    onMutation([{
        target: {closest: selector => selector.includes("#voice-default-preview")},
        addedNodes: [{nodeType: 1, matches: () => false}],
    }]);
    await players.output.play();
    const args = ["sentence-key", 4, null];
    assert.deepEqual([...app.switchSentence(...args)], args);
    assert.ok(Object.values(playback).every(element => element.inert));
    app.sentenceReady();
    assert.ok(Object.values(playback).every(element => !element.inert));
    assert.equal(players.output.paused, false);
    for (const id of ["default-preview", "preview", "original"]) {
        await players[id].play();
        assert.equal(players.output.paused, true);
        app.switchSentence(...args);
        assert.equal(players[id].paused, true);
    }
});
