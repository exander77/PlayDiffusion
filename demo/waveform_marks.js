() => {
    // WaveSurfer 7.4 (Gradio 5.31) tiles the full waveform into canvases in
    // an open shadow root. Playback reveals separate progress canvases.
    const players = ["edit-input-audio", "edit-output-audio"];
    const colors = [["#d17912", "#9d5205"], ["#168564", "#095d44"]];
    const saved = new WeakMap();
    let marks;
    let metadataNode;
    let pending = false;
    const roots = players.map(() => ({ root: null, observer: null }));

    function colorTile(canvas, wrapperWidth, index) {
        const original = saved.get(canvas);
        if (original && original.marks === marks && original.width === wrapperWidth) return;

        const ctx = canvas.getContext("2d");
        if (original) {
            ctx.save();
            ctx.globalCompositeOperation = "copy";
            ctx.drawImage(original.bitmap, 0, 0);
            ctx.restore();
            saved.delete(canvas);
        }
        if (!marks || !canvas.width || !canvas.height) return;
        const duration = marks.durations[index];
        const tileLeft = parseFloat(canvas.style.left);
        const tileWidth = parseFloat(canvas.style.width);
        if (!(duration > 0 && tileWidth > 0 && wrapperWidth > 0)) return;

        const spans = [];
        for (const range of marks.ranges) {
            const start = range[index * 2] * wrapperWidth / duration - tileLeft;
            const end = range[index * 2 + 1] * wrapperWidth / duration - tileLeft;
            if (start < tileWidth && end > 0 && end > start) {
                const scale = canvas.width / tileWidth;
                spans.push([Math.max(0, start) * scale, Math.min(tileWidth, end) * scale]);
            }
        }
        if (!spans.length) return;
        const bitmap = original?.bitmap || canvas.cloneNode(false);
        if (!original) bitmap.getContext("2d").drawImage(canvas, 0, 0);
        saved.set(canvas, { bitmap, marks, width: wrapperWidth });

        ctx.save();
        ctx.globalCompositeOperation = "source-atop"; // Keep gaps and background transparent.
        ctx.fillStyle = colors[index][canvas.closest(".progress") ? 1 : 0];
        for (const [left, right] of spans) ctx.fillRect(left, 0, right - left, canvas.height);
        ctx.restore();
    }

    function seekToFirstEdit(root, wrapper, index, binding) {
        const audio = root.querySelector("audio");
        const channel = wrapper.querySelector(".canvases > div");
        if (!audio || !channel) return;
        // WaveSurfer replaces the channel after decoding and Gradio resets the
        // playhead on ready. Metadata can arrive while the old waveform is visible.
        const redrawn = binding.channel !== channel;
        if (redrawn) {
            binding.channel = channel;
            binding.decodedSrc = audio.src;
        }
        const first = marks?.ranges[0];
        if (!first || !audio.currentSrc || audio.currentSrc !== binding.decodedSrc ||
            audio.readyState < 1 || !Number.isFinite(audio.duration)) return;
        if (binding.userRun === marks.run) return;
        if (binding.run === marks.run && binding.seekSrc === audio.currentSrc) {
            // Gradio may finish two asynchronous decodes of the same URL.
            // Its second ready handler calls stop(), returning the playhead
            // to zero even though we already sought after the first decode.
            if (!redrawn || audio.currentTime !== 0 || !audio.paused) return;
        }
        audio.currentTime = Math.min(audio.duration, Math.max(0, first[index * 2] - 5));
        binding.run = marks.run;
        binding.seekSrc = audio.currentSrc;
    }

    function draw() {
        pending = false;
        const node = document.querySelector("#edit-wave-marks [data-wave-marks]");
        if (node !== metadataNode) {
            metadataNode = node;
            marks = node ? JSON.parse(node.dataset.waveMarks) : null;
        }
        players.forEach((id, index) => {
            const host = document.querySelector(`#${id} #waveform > div`);
            const root = host?.shadowRoot;
            const binding = roots[index];
            if (binding.root !== root) {
                binding.observer?.disconnect();
                binding.root?.removeEventListener("loadedmetadata", schedule, true);
                binding.root = root;
                binding.channel = null;
                binding.run = null;
                if (root) {
                    root.addEventListener("loadedmetadata", schedule, true);
                    binding.observer = new MutationObserver(schedule);
                    binding.observer.observe(root, { subtree: true, childList: true });
                }
            }
            const wrapper = root?.querySelector('[part="wrapper"]');
            if (!wrapper || !wrapper.clientWidth) return;
            seekToFirstEdit(root, wrapper, index, binding);
            wrapper.querySelectorAll(".canvases canvas, .progress canvas").forEach(canvas =>
                colorTile(canvas, wrapper.clientWidth, index));
        });
    }

    function schedule() {
        if (!pending) {
            pending = true;
            requestAnimationFrame(draw);
        }
    }

    // Let a deliberate seek (including a seek to zero) survive later
    // redraws. Gradio also supports global left/right arrow shortcuts.
    function noteManualSeek(event) {
        if (!event.target.closest?.("#waveform, button.skip, button.rewind")) return;
        const index = players.findIndex(id => event.target.closest(`#${id}`));
        if (index >= 0) roots[index].userRun = marks?.run;
    }
    document.addEventListener("pointerdown", noteManualSeek, true);
    document.addEventListener("click", noteManualSeek, true);
    document.addEventListener("keydown", event => {
        if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
            roots.forEach(binding => { binding.userRun = marks?.run; });
        }
    }, true);

    // Audio uploads and Gradio output updates replace their player hosts.
    // Zooming or resizing replaces canvas tiles inside the observed shadow roots.
    const observer = new MutationObserver(records => {
        if (records.some(({ target }) => target.nodeType === 1 &&
            target.closest("#edit-wave-marks, #edit-input-audio, #edit-output-audio"))) schedule();
    });
    observer.observe(document.body, { childList: true, subtree: true });
    schedule();
}
