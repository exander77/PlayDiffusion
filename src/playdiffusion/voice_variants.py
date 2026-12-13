"""Model-specific alternatives for an optional comparison of voice takes."""

import numpy as np
import soundfile as sf


def _native_references(reference):
    """Vary the speech inside PlayDiffusion's 30-second reference window."""
    with sf.SoundFile(reference) as audio:
        rate = audio.samplerate
        if len(audio) >= 15 * rate:
            for seconds in (15, 10):
                length = seconds * rate
                if length == len(audio):
                    continue
                audio.seek((len(audio) - length) // 2)
                yield f"Middle {seconds} s", audio.read(length, dtype="float32", always_2d=True), rate
            return

        speech = audio.read(len(audio), dtype="float32", always_2d=True)
        if not len(speech):
            return
        clip = np.pad(speech, ((0, round(.12 * rate)), (0, 0)))
        # A near-15 s clip with the trailing pause can already fill the window.
        twice = min(2 * len(clip), 30 * rate)
        yield "Reference repeated twice", np.resize(clip, (twice, audio.channels)), rate
        if twice < 30 * rate:
            yield "Reference repeated to 30 s", np.resize(clip, (30 * rate, audio.channels)), rate


def variants(backend, primary, factory, reference, options, count, directory, *, cosy_mode="standard"):
    """Return up to count (converter, label, setting overrides) tuples, original first."""
    takes = [(primary, "Current settings", {})]
    if count == 1:
        return takes

    def add(label, **overrides):
        takes.append((factory(reference, **{**options, **overrides}), label, overrides))

    if backend == "seed-vc":
        current = (options.get("steps", 30), options.get("similarity", .7), options.get("intelligibility", 0))
        for strength, label in ((0., "Gentle"), (.35, "Low similarity guidance"), (.7, "Default guidance")):
            if current == (30, strength, 0.):
                continue
            add(label, steps=30, similarity=strength, intelligibility=0.)
            if len(takes) == count:
                break
    elif backend == "miocodec":
        context = not options.get("reference_context", False)
        add("With reference context" if context else "Without reference context", reference_context=context)
    elif backend == "playdiffusion":
        for label, samples, rate in _native_references(reference):
            if not np.isfinite(samples).all() or samples.mean(axis=1).std() < 1e-5:
                continue
            path = directory / f"variant-{len(takes)}.wav"
            sf.write(path, samples, rate, subtype="FLOAT")
            takes.append((factory(str(path)), label, {"reference_variant": label}))
            if len(takes) == count:
                break
    elif backend == "humaneness":
        for i in range(1, count):
            seed = (options.get("humaneness_seed", 0) + i) % (2 ** 31)
            add(f"Flow seed {seed}", humaneness_seed=seed)
    elif backend == "cosyvoice" and cosy_mode != "standard":
        from .voice_reference_variants import reference_variants

        # Score against the original prepared reference even when conditioning
        # on a shorter, cleaner excerpt. All takes share the source clock.
        if cosy_mode != "references":
            current = options["cosy_guidance"]
            steps = options["cosy_steps"]
            # Start with stronger guidance for the standard 0.7 setting.
            # If already using strong guidance, try a gentler one first.
            strengths = (1., .4) if current < .85 else (.4, 1.)
            other_steps = 15 if steps < 15 else 10
            for strength in strengths:
                if current == strength:
                    strength = .7
                add(f"Guidance {strength:g} · {other_steps} steps",
                    cosy_guidance=strength, cosy_steps=other_steps)
                if len(takes) == count or cosy_mode == "advanced":
                    break
        if cosy_mode != "acoustic" and len(takes) < count:
            for path, label in reference_variants(reference, directory, count - len(takes)):
                takes.append((factory(path, **options), label, {"reference_variant": label}))
        # If there was too little clean speech for distinct reference cuts,
        # still offer a different take using the original padding strategy.
        while len(takes) < count:
            guard = len(takes) * 40
            add(f"Extra {guard} ms on each side", extra_guard_ms=guard)
    elif backend in ("cosyvoice", "chatterbox", "vevo2"):
        for guard in (40, 80):
            add(f"Extra {guard} ms on each side", extra_guard_ms=guard)
            if len(takes) == count:
                break
    else:
        raise ValueError("Unknown voice conversion model.")
    return takes
