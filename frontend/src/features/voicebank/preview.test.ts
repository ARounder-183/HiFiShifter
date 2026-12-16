import { afterEach, expect, it, vi } from "vitest";
vi.mock("../../services/api/voicebank", () => ({ voicebankApi: { audio: vi.fn() } }));
vi.mock("../fileBrowser/audioPreview", () => ({ audioPreview: { stop: vi.fn() } }));
import { voicebankApi } from "../../services/api/voicebank";
import { phrasePreview } from "./preview";
const started = vi.fn();
class Context {
    currentTime = 0;
    destination = {};
    resume = async () => {};
    createBuffer = () => ({
        length: 1000,
        numberOfChannels: 1,
        getChannelData: () => new Float32Array(1000),
    });
    createBufferSource = () => ({
        connect: vi.fn(),
        disconnect: vi.fn(),
        start: started,
        stop: vi.fn(),
        onended: null,
    });
    createGain = () => ({
        connect: vi.fn(),
        disconnect: vi.fn(),
        gain: {
            setValueAtTime: vi.fn(),
            linearRampToValueAtTime: vi.fn(),
            cancelScheduledValues: vi.fn(),
        },
    });
}
vi.stubGlobal("AudioContext", Context);
const data = {
    channels: 1,
    sampleRate: 1000,
    pcmBase64: btoa(String.fromCharCode(...new Uint8Array(4000))),
};
afterEach(() => {
    phrasePreview.stop();
    vi.clearAllMocks();
});
it("auditions the actual source interval, including material after the prefix", async () => {
    vi.mocked(voicebankApi.audio).mockResolvedValue(data);
    await phrasePreview.play([
        { path: "later", start: 0.6, end: 0.9, offset: 0, fadeIn: 0.003, fadeOut: 0.003 },
    ]);
    expect(started).toHaveBeenCalledWith(0.025, 0.6, expect.closeTo(0.3));
});
it("cannot start stale decoding after stop or candidate change", async () => {
    let resolve!: (d: typeof data) => void;
    vi.mocked(voicebankApi.audio).mockReturnValue(
        new Promise((r) => {
            resolve = r;
        }),
    );
    const pending = phrasePreview.play([
        { path: "slow", start: 0.1, end: 0.2, offset: 0, fadeIn: 0, fadeOut: 0 },
    ]);
    await Promise.resolve();
    phrasePreview.stop();
    resolve(data);
    await pending;
    expect(started).not.toHaveBeenCalled();
    expect(phrasePreview.isPlaying()).toBe(false);
});
