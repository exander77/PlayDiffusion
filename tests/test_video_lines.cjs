const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const {test} = require("node:test");
const {runInNewContext} = require("node:vm");

function editor(names = ["Speaker 1", "Speaker 2", "Uncertain"]) {
    const handlers = {};
    let approvals = 0;
    const window = {playDiffusionPreferences: {async confirmH3() { approvals++; return approvals > 1; }}};
    const lines = names.map((name, i) => {
        const input = {disabled: name === "Uncertain", checked: false, matches: s => s.endsWith(" input")};
        const select = {value: name, matches: s => s.endsWith("select"), closest: () => row};
        const textarea = {value: "Text " + i, matches: s => s.endsWith(" textarea"),
            closest: s => s === "tr" ? row : null};
        const row = {input, select, textarea, dataset: {id: String(i)}, querySelector: key => row[key]};
        return row;
    });
    const table = {dataset: {version: "v1"}, querySelectorAll: () => lines};
    const counter = {}, unassigned = {};
    const speakerCounts = ["Speaker 1", "Speaker 2"].map(dubSpeaker => ({dataset: {dubSpeaker}}));
    const elements = {"#dub-count": counter, "#dub-unassigned": unassigned, "#dub-lines .sentence-scroll": table};
    const document = {querySelector: selector => elements[selector] ?? null,
        querySelectorAll: selector => selector === "[data-dub-speaker]" ? speakerCounts : [],
        addEventListener(name, fn) { handlers[name] = fn; }};
    const script = readFileSync(join(__dirname, "../demo/video_lines.js"), "utf8");
    runInNewContext(`(${script})()`, {window, document});
    const ui = window.playDiffusionDubbing;
    async function request(action) {
        const args = [null, "film", null, "0", "confirmed",
                      "Alice", "cosyvoice", "", "upload", null, null, null,
                      "Bob", "wangp", "", "upload", null, null, null];
        return ui.request(args, 5, ["Speaker 1", "Speaker 2"], action);
    }
    return {ui, lines, request, handlers, counter, unassigned, speakerCounts, elements, approvals: () => approvals};
}

test("full movie preview follows the download URL and releases stale video when cleared", () => {
    const {ui, elements} = editor();
    const video = {
        parentElement: {hidden: true}, nextElementSibling: {hidden: true},
        paused: false, loaded: false,
        pause() { this.paused = true; },
        load() { this.loaded = true; },
        hasAttribute(name) { return name in this; },
        removeAttribute(name) { delete this[name]; },
    };
    elements["#batch video"] = video;
    const partial = {url: "/gradio_api/file=/cache/a/partial%20dub.mp4"};
    const complete = {url: "/gradio_api/file=/cache/b/complete.mp4"};
    ui.preview("batch", partial);
    assert.equal(video.src, partial.url);
    assert.equal(video.parentElement.hidden, false);
    video.onerror();
    assert.equal(video.nextElementSibling.hidden, false);

    video.paused = false;
    ui.preview("batch", [complete]);
    assert.equal(video.paused, true);
    assert.equal(video.src, complete.url);
    assert.equal(video.parentElement.hidden, false);
    assert.equal(video.nextElementSibling.hidden, true);

    video.paused = video.loaded = false;
    ui.preview("batch", null);
    assert.equal(video.paused, true);
    assert.equal(video.loaded, true);
    assert.equal(video.hasAttribute("src"), false);
    assert.equal(video.parentElement.hidden, true);
    video.onerror();
    assert.equal(video.nextElementSibling.hidden, true);
});

test("preview updates ignore a missing player", () => {
    const {ui} = editor();
    ui.preview("manual", {url: "/gradio_api/file=/cache/movie.mp4"});
    ui.preview("manual", null);
});

function moviePlayer(elements, id) {
    const audio = {
        nextElementSibling: {}, currentTime: 0,
        pause() { this.paused = true; },
        play() { this.paused = false; return Promise.resolve(); },
        load() {},
        removeAttribute(name) { delete this[name]; },
    };
    const video = {
        parentElement: {querySelector: () => audio}, nextElementSibling: {},
        currentTime: 0, duration: 22, volume: .5, muted: false, playbackRate: 1.5,
        pause() {}, load() {}, canPlayType: () => "",
        hasAttribute(name) { return name in this; },
        removeAttribute(name) { delete this[name]; },
    };
    elements[`#${id} video`] = video;
    return {video, audio};
}

test("Inpaint cues the first edit and plays its WAV when the browser lacks the MP4 audio codec", () => {
    const {ui, elements} = editor();
    const id = "edit-result-preview";
    const {video, audio} = moviePlayer(elements, id);
    elements["#edit-wave-marks [data-wave-marks]"] = {
        dataset: {waveMarks: JSON.stringify({ranges: [[10, 11, 12, 13]]})},
    };
    const movie = {url: "/film.mp4"}, wav = {url: "/edit.wav"};
    ui.preview(id, movie, wav, "original", "alac");
    video.onloadedmetadata();
    assert.equal(video.currentTime, 7);
    assert.equal(audio.src, wav.url);
    assert.equal(audio.nextElementSibling.hidden, false);
    video.onplaying();
    assert.equal(audio.paused, false);
    assert.equal(audio.currentTime, 7);
    assert.equal(audio.playbackRate, 1.5);
    assert.equal(audio.volume, .5);
    video.onseeking();
    assert.equal(audio.paused, true);
    video.currentTime = 14;
    video.muted = true;
    video.onplaying();
    assert.equal(audio.currentTime, 14);
    assert.equal(audio.muted, true);
    video.onerror();
    assert.equal(audio.paused, true);

    video.canPlayType = () => "probably";
    ui.preview(id, movie, wav, "alac");
    assert.equal(audio.src, undefined);
    assert.equal(audio.nextElementSibling.hidden, true);
    assert.equal(video.onplaying, null);
    ui.preview(id, null, wav, "alac");
    assert.equal(video.onloadedmetadata, null);
    assert.equal(video.parentElement.hidden, true);
});

test("Voice Conversion previews ignore Inpaint marks and keep their WAV fallbacks independent", () => {
    const {ui, elements} = editor();
    elements["#edit-wave-marks [data-wave-marks]"] = {
        dataset: {waveMarks: JSON.stringify({ranges: [[10, 11, 12, 13]]})},
    };
    const best = moviePlayer(elements, "voice-best-movie-preview");
    const base = moviePlayer(elements, "voice-default-movie-preview");
    ui.preview("voice-best-movie-preview", {url: "/best.mp4"}, {url: "/best.wav"}, "alac");
    ui.preview("voice-default-movie-preview", {url: "/default.mp4"}, {url: "/default.wav"}, "original", "alac");
    for (const {video} of [base, best]) {
        assert.equal(video.onloadedmetadata, null);
        assert.equal(video.currentTime, 0);
    }
    assert.equal(base.audio.src, "/default.wav");
    assert.equal(best.audio.src, "/best.wav");
    best.video.currentTime = 3;
    best.video.onplaying();
    assert.equal(best.audio.currentTime, 3);
    assert.equal(base.audio.currentTime, 0);
    assert.equal(base.audio.paused, true);

    ui.preview("voice-default-movie-preview", null);
    assert.equal(base.audio.src, undefined);
    assert.equal(base.video.parentElement.hidden, true);
    assert.equal(best.audio.paused, false);
    assert.equal(best.video.src, "/best.mp4");
    ui.preview("voice-best-movie-preview", {url: "/aac.mp4"}, {url: "/best.wav"}, "aac");
    assert.equal(best.audio.paused, true);
    assert.equal(best.audio.src, undefined);
    assert.equal(best.video.onplaying, null);
});

test("global and per-speaker controls preserve unrelated lines and omit uncertain ones", () => {
    const {ui, lines, handlers, counter} = editor(["Speaker 1", "Speaker 2", "Speaker 1", "Uncertain"]);
    function expect(...checks) {
        assert.deepEqual(lines.map(row => row.input.checked), checks);
        assert.equal(counter.textContent, checks.filter(Boolean).length + " of 4 lines selected");
    }
    ui.select(true);
    expect(true, true, true, false);
    lines[0].input.checked = false;
    handlers.change({target: lines[0].input});
    expect(false, true, true, false);
    ui.select("invert", "Speaker 1");
    expect(true, true, false, false);
    ui.select(false, "Speaker 1");
    expect(false, true, false, false);
    ui.select("invert");
    expect(true, false, true, false);
    ui.select(false);
    expect(false, false, false, false);
    ui.select(true, "Speaker 1");
    expect(true, false, true, false);
});

test("new assignments select the line and moving between known speakers respects manual exclusions", () => {
    const {lines, handlers, counter, speakerCounts} = editor();
    const {select, input} = lines[2];
    function assign(name, checked) {
        select.value = name;
        handlers.change({target: select});
        assert.equal(input.disabled, name === "Uncertain");
        assert.equal(input.checked, checked);
        assert.equal(counter.textContent, (checked ? 1 : 0) + " of 3 lines selected");
    }
    assign("Speaker 1", true);
    assert.equal(speakerCounts[0].textContent, "1 of 2 lines selected");
    assign("Speaker 2", true);
    assert.equal(speakerCounts[0].textContent, "0 of 1 lines selected");
    assert.equal(speakerCounts[1].textContent, "1 of 2 lines selected");
    input.checked = false;
    assign("Speaker 1", false);
    assign("Uncertain", false);
    assign("Speaker 2", true);
    assign("Uncertain", false);
});

test("only selects all lines for one speaker and ignores a missing or invalid target", () => {
    const {ui, lines, counter, speakerCounts} = editor(["Speaker 1", "Speaker 2", "Speaker 1", "Uncertain"]);
    ui.select(true);
    ui.select("only", "Speaker 2");
    assert.deepEqual(lines.map(row => row.input.checked), [false, true, false, false]);
    ui.select("only", "Speaker 1");
    assert.equal(counter.textContent, "2 of 4 lines selected");
    assert.equal(speakerCounts[0].textContent, "2 of 2 lines selected");
    assert.equal(speakerCounts[1].textContent, "0 of 1 lines selected");
    for (const key of [undefined, "Uncertain", "unknown"]) {
        ui.select("only", key);
        assert.deepEqual(lines.map(row => row.input.checked), [true, false, true, false]);
    }
});

test("empty dialogue and unresolved speakers remain unselected", () => {
    for (const names of [[], ["Uncertain"]]) {
        const {ui, counter} = editor(names);
        for (const action of [true, "invert", false]) {
            ui.select(action);
            assert.equal(counter.textContent, "0 of " + names.length + " lines selected");
        }
    }
});

test("the original-audio warning counts only uncertain lines and disappears after assignment", () => {
    const {ui, lines, handlers, unassigned} = editor(["Speaker 1", "Uncertain", "Uncertain"]);
    ui.select(false);
    assert.equal(unassigned.textContent, "2 uncertain lines will keep original audio.");
    lines[1].select.value = "Speaker 2";
    handlers.change({target: lines[1].select});
    assert.equal(unassigned.textContent, "1 uncertain line will keep original audio.");
    lines[2].select.value = "Speaker 1";
    handlers.change({target: lines[2].select});
    assert.equal(unassigned.textContent, "");
});

test("H3 as a backup for CineForge requires consent before building", async () => {
    const {ui, approvals} = editor(["Speaker 1"]);
    ui.select(true);
    const args = [null, "film", null, "0", "wangp", "", "Alice", "cineforge", "", "upload", null, null, null];
    assert.equal((await ui.request(args, 6, ["Speaker 1"], "build"))[5], "cancel");
    assert.equal((await ui.request(args, 6, ["Speaker 1"], "export"))[5], "");
    assert.equal(approvals(), 1);
});

test("one-click MP4 captures current edits and requires consent for any selected H3 speaker", async () => {
    const {ui, request, lines, approvals} = editor();
    ui.select(true, "Speaker 1");
    assert.equal((await request("build"))[4], "");
    assert.equal(approvals(), 0);
    ui.select(true, "Speaker 2");
    lines[1].textarea.value = "Changed before clicking";
    assert.equal((await request("build"))[4], "cancel");
    const values = await request("build");
    assert.equal(values[4], "confirmed");
    assert.deepEqual(JSON.parse(values[2]), ["v1", [
        ["0", "Speaker 1", "Text 0", true], ["1", "Speaker 2", "Changed before clicking", true],
        ["2", "Uncertain", "Text 2", false],
    ]]);
});

test("video consent is required only when generating for a selected H3 speaker", async () => {
    const {ui, request, approvals} = editor();
    ui.select(true, "Speaker 1");
    assert.equal((await request("generate"))[4], "");
    ui.select(true);
    for (const action of ["split", "add", "export", "redo"]) assert.equal((await request(action))[4], "");
    assert.equal(approvals(), 0);
    assert.equal((await request("generate"))[4], "cancel");
    assert.equal((await request("generate"))[4], "confirmed");
});

test("video assignments, last typed text and checkboxes are submitted together", async () => {
    const {ui, lines, request, handlers} = editor();
    ui.select(true);
    assert.equal(lines[2].input.checked, false);
    lines[2].select.value = "Speaker 2";
    handlers.change({target: lines[2].select});
    lines[2].textarea.value = "New dialogue";
    handlers.input({target: lines[2].textarea});
    lines[0].select.value = "Uncertain";
    handlers.change({target: lines[0].select});
    assert.deepEqual(JSON.parse((await request("merge"))[2]), ["v1", [
        ["0", "Uncertain", "Text 0", false], ["1", "Speaker 2", "Text 1", true],
        ["2", "Speaker 2", "New dialogue", true],
    ]]);
});
