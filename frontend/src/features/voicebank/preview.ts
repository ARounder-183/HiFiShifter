import { voicebankApi } from "../../services/api/voicebank";
import { audioPreview } from "../fileBrowser/audioPreview";
import type { Part } from "./model";

/** Bounded, on-demand phrase PCM shared by calibration, waveform and search preview. */
class PhrasePreview {
    private ctx: AudioContext | null = null;
    private cache = new Map<string, AudioBuffer>();
    private pending = new Map<string, Promise<AudioBuffer>>();
    private sources: AudioBufferSourceNode[] = [];
    private gains: GainNode[] = [];
    private session = 0;
    private startTime = 0;
    private startOffset = 0;
    private length = 0;
    private looping = false;
    private active = false;
    private onFinish: (() => void) | undefined;
    private context() {
        return (this.ctx ??= new AudioContext());
    }
    cachedBuffer(path: string): AudioBuffer | undefined {
        return this.cache.get(path);
    }
    async buffer(path: string): Promise<AudioBuffer> {
        const existing = this.cache.get(path);
        if (existing) {
            this.cache.delete(path);
            this.cache.set(path, existing);
            return existing;
        }
        const request = this.pending.get(path);
        if (request) return request;
        const promise = (async () => {
            const data = await voicebankApi.audio(path);
            const bytes = Uint8Array.from(atob(data.pcmBase64), (c) => c.charCodeAt(0));
            const pcm = new Float32Array(bytes.buffer);
            const buffer = this.context().createBuffer(
                data.channels,
                pcm.length / data.channels,
                data.sampleRate,
            );
            for (let ch = 0; ch < data.channels; ch++) {
                const channel = buffer.getChannelData(ch);
                for (let i = 0; i < channel.length; i++) channel[i] = pcm[i * data.channels + ch];
            }
            this.cache.set(path, buffer);
            let bytesUsed = [...this.cache.values()].reduce(
                (n, b) => n + b.length * b.numberOfChannels * 4,
                0,
            );
            while (bytesUsed > 64 * 1024 * 1024 && this.cache.size > 1) {
                const key = this.cache.keys().next().value!;
                const b = this.cache.get(key)!;
                bytesUsed -= b.length * b.numberOfChannels * 4;
                this.cache.delete(key);
            }
            return buffer;
        })();
        this.pending.set(path, promise);
        try {
            return await promise;
        } finally {
            this.pending.delete(path);
        }
    }
    stop() {
        this.session++;
        for (const s of this.sources) {
            s.onended = null;
            try {
                s.stop();
            } catch {
                /* already ended */
            }
            s.disconnect();
        }
        this.sources = [];
        this.active = false;
        for (const gain of this.gains) gain.disconnect();
        this.gains = [];
        const finish = this.onFinish;
        this.onFinish = undefined;
        finish?.();
    }
    isPlaying() {
        return this.active;
    }
    position() {
        if (!this.active || !this.ctx) return null;
        const elapsed = Math.max(0, this.ctx.currentTime - this.startTime);
        return (
            this.startOffset +
            (this.looping ? elapsed % this.length : Math.min(this.length, elapsed))
        );
    }
    async play(parts: Part[], options: { loop?: boolean; onEnd?: () => void } = {}) {
        this.stop();
        if (!parts.length) return;
        audioPreview.stop();
        const id = this.session;
        const ctx = this.context();
        await ctx.resume();
        const buffers = await Promise.all(parts.map((p) => this.buffer(p.path)));
        if (id !== this.session) return;
        const first = Math.min(...parts.map((p) => p.offset));
        this.startTime = ctx.currentTime + 0.025;
        this.startOffset = parts[0].start;
        this.length = Math.max(...parts.map((p) => p.offset + p.end - p.start)) - first;
        this.looping = !!options.loop;
        this.active = true;
        this.onFinish = options.onEnd;
        const finish = () => {
            if (id === this.session && !options.loop) this.stop();
        };
        let last = 0;
        parts.forEach((p, i) => {
            const source = ctx.createBufferSource(),
                gain = ctx.createGain();
            this.gains.push(gain);
            source.buffer = buffers[i];
            source.connect(gain);
            gain.connect(ctx.destination);
            const when = this.startTime + p.offset - first,
                duration = p.end - p.start;
            const fadeIn = Math.min(duration / 2, p.fadeIn),
                fadeOut = Math.min(duration / 2, p.fadeOut);
            gain.gain.setValueAtTime(fadeIn ? 0 : 1, when);
            gain.gain.linearRampToValueAtTime(1, when + fadeIn);
            gain.gain.setValueAtTime(1, when + duration - fadeOut);
            gain.gain.linearRampToValueAtTime(0, when + duration);
            if (options.loop && parts.length === 1) {
                source.loop = true;
                source.loopStart = p.start;
                source.loopEnd = p.end;
                gain.gain.cancelScheduledValues(when);
                gain.gain.setValueAtTime(1, when);
                source.start(when, p.start);
            } else source.start(when, p.start, duration);
            this.sources.push(source);
            if (p.offset + duration >= parts[last].offset + parts[last].end - parts[last].start)
                last = i;
        });
        this.sources[last].onended = finish;
    }
}
export const phrasePreview = new PhrasePreview();
