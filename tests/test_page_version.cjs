const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const {test} = require("node:test");
const {runInNewContext} = require("node:vm");

function page() {
    const notices = [], requests = [], handlers = {};
    let id = 42, mismatch = false, reloads = 0;
    const location = {href: "https://example.test/dub/", origin: "https://example.test", reload() { reloads++; }};
    const document = {
        createElement: () => ({style: {}, setAttribute() {}, append(button) { this.button = button; }}),
        body: {append: item => notices.push(item)},
        addEventListener: (event, fn) => handlers[event] = fn,
    };
    const window = {
        gradio_config: {root: "/dub/", api_prefix: "/gradio_api", app_id: id},
        addEventListener: document.addEventListener,
        async fetch(input, init) {
            requests.push({input, init});
            if (mismatch && init?.method === "POST") {
                return new Response("", {status: 409, headers: {"X-PlayDiffusion-Reload": "1"}});
            }
            return Response.json({app_id: id});
        },
    };
    const script = readFileSync(join(__dirname, "../demo/page_version.js"), "utf8");
    runInNewContext(`(${script})("active")`, {window, location, document, URL, Headers});
    return {window, handlers, requests, notices, count: () => reloads,
        restart() { id++; }, reject() { mismatch = true; }};
}

test("only this app's Gradio POST requests include the page version", async () => {
    const {window, requests} = page();
    assert.equal(requests[0].input, "/dub/gradio_api/app_id");
    for (const url of ["/dub/gradio_api/run/predict", "/dub/gradio_api/queue/join?"]) {
        await window.fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}});
        const headers = requests.at(-1).init.headers;
        assert.equal(headers.get("x-playdiffusion-page"), "active");
        assert.equal(headers.get("content-type"), "application/json");
    }
    for (const url of ["https://other.example/dub/gradio_api/run/predict", "/other/gradio_api/queue/join"]) {
        await window.fetch(url, {method: "POST"});
        assert.equal(requests.at(-1).init.headers, undefined);
    }
});

test("restarting shows one notice and waits for the user before reloading", async () => {
    const {handlers, notices, restart, count} = page();
    await handlers.focus();
    assert.equal(notices.length, 0);
    restart();
    await handlers.visibilitychange();
    await handlers.pageshow();
    assert.equal(notices.length, 1);
    assert.equal(count(), 0);
    notices[0].button.onclick();
    assert.equal(count(), 1);
});

test("a stale POST detected between checks prompts for reload", async () => {
    const {window, notices, reject} = page();
    reject();
    const res = await window.fetch("/dub/gradio_api/queue/join", {method: "POST"});
    assert.equal(res.status, 409);
    assert.equal(notices.length, 1);
});
