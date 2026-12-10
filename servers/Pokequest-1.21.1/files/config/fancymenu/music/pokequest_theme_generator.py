#!/usr/bin/env python3
"""
Pokequest main menu theme - original composition, generated entirely by code.

Every melody, bass line, chord and rhythm below was written note by note for
this project (G major, 92 BPM, 4/4, 40 bars, ~104 s). Nothing is sampled,
transcribed or derived from any existing soundtrack.

Outputs: WAV (16-bit PCM, 44.1 kHz stereo), MIDI (type 1), and (via ffmpeg)
OGG Vorbis. The audio loops seamlessly: the reverb / release tail that runs
past the final bar is folded back onto the beginning of the file.
"""
import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve

SR = 44100
BPM = 92
EIGHTH = 60.0 / BPM / 2.0          # seconds per eighth note
BARS = 40
STEPS = BARS * 8                   # total eighth-note steps
N = int(round(STEPS * EIGHTH * SR))  # exact loop length in samples
TAIL = int(3.0 * SR)               # overlap tail folded onto the start

# ----------------------------------------------------------------- helpers
NOTE_BASE = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}


def midi(name):
    """'F#5' -> 78, 'Bb3' -> 58"""
    n = NOTE_BASE[name[0]]
    i = 1
    if name[i] == '#':
        n += 1; i += 1
    elif name[i] == 'b':
        n -= 1; i += 1
    return 12 * (int(name[i:]) + 1) + n


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


# --------------------------------------------------------------- harmony
# One chord per bar. (root name, chord tones for arpeggio/pad, bass notes)
CH = {
    'G':     ('G2',  ['G3', 'B3', 'D4', 'G4']),
    'Em7':   ('E2',  ['E3', 'G3', 'B3', 'D4']),
    'Cmaj7': ('C3',  ['C3', 'E3', 'G3', 'B3']),
    'D':     ('D3',  ['D3', 'F#3', 'A3', 'D4']),
    'Bm':    ('B2',  ['B2', 'D3', 'F#3', 'B3']),
    'Am7':   ('A2',  ['A2', 'C3', 'E3', 'G3']),
    'D7sus': ('D3',  ['D3', 'G3', 'A3', 'C4']),
    'Em':    ('E2',  ['E3', 'G3', 'B3', 'E4']),
    'C':     ('C3',  ['C3', 'E3', 'G3', 'C4']),
    'Bm7':   ('B2',  ['B2', 'D3', 'F#3', 'A3']),
    'Am':    ('A2',  ['A2', 'C3', 'E3', 'A3']),
}
# fifth above bass root (for the bass pattern)
FIFTH = {'G': 'D3', 'Em7': 'B2', 'Cmaj7': 'G3', 'D': 'A3', 'Bm': 'F#3',
         'Am7': 'E3', 'D7sus': 'A3', 'Em': 'B2', 'C': 'G3', 'Bm7': 'F#3',
         'Am': 'E3'}

A_CH = ['G', 'Em7', 'Cmaj7', 'D', 'G', 'Bm', 'Am7', 'D7sus']
B_CH = ['Em', 'C', 'G', 'D', 'Em', 'C', 'Am', 'D']
BR_CH = ['Cmaj7', 'Bm7', 'Em', 'Em', 'Cmaj7', 'Am7', 'D', 'D']
SECTIONS = [
    ('A', A_CH), ('B', B_CH), ('A2', A_CH), ('BR', BR_CH), ('B2', B_CH),
]

# --------------------------------------------------------------- melodies
# (note, length in eighth notes); each bar sums to 8 eighths. None = rest.
A_MEL = [
    [('D5', 3), ('B4', 1), ('G4', 2), ('A4', 2)],
    [('B4', 2), ('E5', 3), ('D5', 1), ('B4', 2)],
    [('C5', 3), ('E5', 1), ('G5', 2), ('E5', 2)],
    [('F#5', 4), ('D5', 2), ('A4', 2)],
    [('D5', 2), ('G5', 3), ('F#5', 1), ('E5', 2)],
    [('F#5', 2), ('D5', 3), ('B4', 1), ('D5', 2)],
    [('E5', 3), ('C5', 1), ('A4', 2), ('B4', 2)],
    [('A4', 3), ('C5', 1), ('B4', 2), ('A4', 2)],
]
# second time round: same tune, embellished / lifted at the cadences
A2_MEL = [
    [('D5', 3), ('B4', 1), ('G4', 2), ('A4', 1), ('B4', 1)],
    [('B4', 2), ('E5', 3), ('D5', 1), ('B4', 2)],
    [('C5', 2), ('E5', 2), ('G5', 2), ('B5', 2)],
    [('A5', 3), ('F#5', 1), ('D5', 2), ('A4', 2)],
    [('D5', 2), ('G5', 3), ('F#5', 1), ('E5', 1), ('D5', 1)],
    [('F#5', 2), ('D5', 2), ('B4', 2), ('D5', 2)],
    [('E5', 3), ('G5', 1), ('E5', 2), ('C5', 2)],
    [('B4', 2), ('C5', 2), ('A4', 2), ('B4', 1), ('A4', 1)],
]
B_MEL = [
    [('E5', 2), ('G5', 2), ('B5', 3), ('G5', 1)],
    [('G5', 2), ('E5', 2), ('C5', 2), ('E5', 2)],
    [('D5', 2), ('B4', 2), ('G4', 2), ('B4', 2)],
    [('A4', 2), ('D5', 2), ('F#5', 3), ('E5', 1)],
    [('G5', 3), ('F#5', 1), ('E5', 2), ('B4', 2)],
    [('C5', 2), ('E5', 2), ('G5', 4)],
    [('E5', 3), ('D5', 1), ('C5', 2), ('A4', 2)],
    [('F#5', 2), ('E5', 2), ('D5', 4)],
]
# final reprise ends on a turn that leads back into the first G chord
B2_MEL = B_MEL[:7] + [[('F#5', 2), ('E5', 2), ('D5', 2), ('A4', 2)]]
BR_MEL = [
    [('E5', 4), ('D5', 2), ('C5', 2)],
    [('D5', 4), ('B4', 2), ('A4', 2)],
    [('G4', 2), ('B4', 2), ('E5', 4)],
    [('D5', 2), ('B4', 2), ('G4', 4)],
    [('C5', 2), ('E5', 2), ('G5', 4)],
    [('E5', 3), ('D5', 1), ('C5', 2), ('B4', 2)],
    [('A4', 2), ('D5', 2), ('F#5', 4)],
    [('E5', 2), ('D5', 2), ('A4', 4)],
]
MELODY = {'A': A_MEL, 'A2': A2_MEL, 'B': B_MEL, 'BR': BR_MEL, 'B2': B2_MEL}


# ------------------------------------------------------------ synthesis
def polyblep(t, dt):
    dt = np.broadcast_to(dt, t.shape)
    out = np.zeros_like(t)
    m = t < dt
    x = t[m] / dt[m]
    out[m] = x + x - x * x - 1.0
    m = t > 1.0 - dt
    x = (t[m] - 1.0) / dt[m]
    out[m] = x * x + x + x + 1.0
    return out


def pulse(freq, n, duty=0.5, vib=0.0, vib_delay=0.25):
    """Band-limited pulse wave (PolyBLEP). Optional delayed vibrato."""
    tt = np.arange(n) / SR
    f = np.full(n, freq, dtype=np.float64)
    if vib > 0:
        depth = np.clip((tt - vib_delay) / 0.3, 0, 1) * vib
        f = f * (1.0 + depth * np.sin(2 * np.pi * 5.2 * tt))
    ph = np.cumsum(f / SR) % 1.0
    dt = f / SR
    saw1 = 2 * ph - 1 - polyblep(ph, dt)
    ph2 = (ph + duty) % 1.0
    saw2 = 2 * ph2 - 1 - polyblep(ph2, dt)
    return (saw1 - saw2) * 0.5


def triangle(freq, n):
    ph = (np.arange(n) * freq / SR) % 1.0
    return 4 * np.abs(ph - 0.5) - 1.0


def adsr(n, a, d, s, r):
    """Envelope over n samples; release happens inside the last r seconds."""
    a_n, d_n, r_n = int(a * SR), int(d * SR), int(r * SR)
    env = np.ones(n)
    a_n = min(a_n, n)
    if a_n > 0:
        env[:a_n] = np.linspace(0, 1, a_n, endpoint=False)
    d_end = min(a_n + d_n, n)
    if d_end > a_n:
        env[a_n:d_end] = np.linspace(1, s, d_end - a_n)
    env[d_end:] = s
    r_n = min(r_n, n)
    if r_n > 0:
        env[n - r_n:] *= np.linspace(1, 0, r_n)
    return env


class Mix:
    """Stereo buffers: dry bus and reverb-send bus, longer than the loop."""

    def __init__(self):
        L = N + TAIL
        self.dry = np.zeros((L, 2))
        self.send = np.zeros((L, 2))

    def add(self, start_s, sig, pan=0.0, send=0.2, gain=1.0):
        i0 = int(round(start_s * SR))
        i1 = min(i0 + len(sig), self.dry.shape[0])
        sig = sig[:i1 - i0] * gain
        l = np.cos((pan + 1) * np.pi / 4)
        r = np.sin((pan + 1) * np.pi / 4)
        self.dry[i0:i1, 0] += sig * l
        self.dry[i0:i1, 1] += sig * r
        self.send[i0:i1, 0] += sig * l * send
        self.send[i0:i1, 1] += sig * r * send


def make_reverb(seconds=1.7, seed=7):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    env = np.exp(-t * 3.6)
    ir = np.stack([rng.standard_normal(n) * env, rng.standard_normal(n) * env], 1)
    # gentle low-pass so the tail stays warm
    k = np.ones(6) / 6
    ir = np.stack([np.convolve(ir[:, c], k, mode='same') for c in range(2)], 1)
    ir[0] = 0
    return ir / np.sqrt(np.sum(ir ** 2))


# ----------------------------------------------------------- note events
events = []   # (channel_name, midi_note, start_step, length_steps, velocity)


def ev(ch, name, step, length, vel=90):
    events.append((ch, midi(name) if isinstance(name, str) else name, step, length, vel))


def build_events():
    step0 = 0
    for sec, chords in SECTIONS:
        mel = MELODY.get(sec)
        for b, chord in enumerate(chords):
            base = step0 + b * 8
            root, tones = CH[chord]
            quiet = (sec == 'BR')
            # ---- lead
            s = base
            for note, ln in mel[b]:
                ev('lead', note, s, ln, 100 if not quiet else 80)
                s += ln
            # ---- bass: root, fifth, root, root/fifth (triangle)
            five = FIFTH[chord]
            if quiet:
                ev('bass', root, base, 8, 80)
            else:
                ev('bass', root, base, 2, 95)
                ev('bass', five, base + 2, 2, 85)
                ev('bass', root, base + 4, 2, 95)
                ev('bass', five if b % 2 == 0 else root, base + 6, 2, 80)
            # ---- harmony: arpeggio (pulse 12.5%) or sustained pad in the bridge
            if quiet:
                for tn in tones[:3]:
                    ev('pad', tn, base, 8, 60)
            else:
                pattern = [0, 1, 2, 3, 2, 1, 2, 1] if sec in ('A', 'A2') else [0, 2, 1, 3, 1, 2, 3, 2]
                for k, idx in enumerate(pattern):
                    ev('arp', tones[idx], base + k, 1, 62 if sec != 'A2' else 70)
            # ---- percussion
            if not quiet:
                ev('kick', 36, base, 1, 90)
                ev('kick', 36, base + 4, 1, 80)
                ev('rim', 37, base + 2, 1, 55)
                ev('rim', 37, base + 6, 1, 55)
                for k in range(8):
                    ev('hat', 42, base + k, 1, 40 if k % 2 == 0 else 55)
            else:
                for k in (0, 4):
                    ev('hat', 42, base + k, 1, 35)
        step0 += len(chords) * 8
    # A2 gets an echoing counter-line a sixth below on the downbeats
    a2_start = 16 * 8
    for b in range(8):
        base = a2_start + b * 8
        root, tones = CH[A_CH[b]]
        ev('counter', tones[2], base + 2, 2, 60)
        ev('counter', tones[1], base + 6, 2, 56)


build_events()


# --------------------------------------------------------------- render
def render():
    mix = Mix()
    rng = np.random.default_rng(11)
    for ch, note, step, ln, vel in events:
        t0 = step * EIGHTH
        dur = ln * EIGHTH
        v = vel / 127.0
        if ch == 'lead':
            n = int((dur + 0.12) * SR)
            f = hz(note)
            sig = pulse(f, n, duty=0.25, vib=0.004 if ln >= 3 else 0.0)
            sig *= adsr(n, 0.008, 0.10, 0.75, 0.12)
            sig = sig * 0.9 + 0.35 * pulse(f * 2.0, n, 0.5) * adsr(n, 0.008, 0.06, 0.2, 0.1)
            mix.add(t0, sig, pan=0.0, send=0.35, gain=0.20 * v)
        elif ch == 'counter':
            n = int((dur + 0.15) * SR)
            sig = pulse(hz(note + 12), n, 0.5) * adsr(n, 0.015, 0.1, 0.6, 0.14)
            mix.add(t0, sig, pan=0.35, send=0.4, gain=0.07 * v)
        elif ch == 'arp':
            n = int((dur + 0.10) * SR)
            sig = pulse(hz(note + 12), n, 0.125) * adsr(n, 0.003, 0.07, 0.35, 0.05)
            pan = -0.45 if (step % 2 == 0) else 0.45
            mix.add(t0, sig, pan=pan, send=0.3, gain=0.075 * v)
        elif ch == 'pad':
            n = int((dur + 0.5) * SR)
            sig = (triangle(hz(note), n) * 0.7 + pulse(hz(note), n, 0.5) * 0.3)
            sig *= adsr(n, 0.35, 0.2, 0.8, 0.5)
            mix.add(t0, sig, pan=rng.uniform(-0.5, 0.5), send=0.5, gain=0.08 * v)
        elif ch == 'bass':
            n = int((dur + 0.05) * SR)
            sig = triangle(hz(note), n) * adsr(n, 0.006, 0.12, 0.8, 0.06)
            mix.add(t0, sig, pan=0.0, send=0.04, gain=0.32 * v)
        elif ch == 'kick':
            n = int(0.16 * SR)
            tt = np.arange(n) / SR
            f = 52 + 90 * np.exp(-tt * 45)
            sig = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt * 22)
            mix.add(t0, sig, pan=0.0, send=0.03, gain=0.28 * v)
        elif ch == 'rim':
            n = int(0.05 * SR)
            tt = np.arange(n) / SR
            sig = (rng.standard_normal(n) * 0.6 + np.sin(2 * np.pi * 1700 * tt)) * np.exp(-tt * 90)
            mix.add(t0, sig, pan=0.15, send=0.12, gain=0.07 * v)
        elif ch == 'hat':
            n = int(0.04 * SR)
            tt = np.arange(n) / SR
            noise = rng.standard_normal(n)
            noise = np.diff(noise, prepend=0)       # crude high-pass
            sig = noise * np.exp(-tt * 110)
            mix.add(t0, sig, pan=0.25, send=0.05, gain=0.05 * v)

    ir = make_reverb()
    wet = np.stack([fftconvolve(mix.send[:, c], ir[:, c])[:mix.send.shape[0]] for c in range(2)], 1)
    # light ping-pong echo (dotted-eighth) for sparkle
    d = int(EIGHTH * 1.5 * SR)
    echo = np.zeros_like(wet)
    echo[d:, 0] += 0.22 * mix.send[:-d, 1]
    echo[d:, 1] += 0.22 * mix.send[:-d, 0]
    d2 = 2 * d
    echo[d2:, 0] += 0.10 * mix.send[:-d2, 0]
    echo[d2:, 1] += 0.10 * mix.send[:-d2, 1]
    full = mix.dry + 0.55 * wet + echo

    # ---- seamless loop: fold the overhanging tail back onto the start
    loop = full[:N].copy()
    tail = full[N:N + TAIL]
    loop[:len(tail)] += tail

    # ---- level: comfortable background volume
    loop -= loop.mean(0, keepdims=True)
    rms = np.sqrt(np.mean(loop ** 2))
    target_rms = 10 ** (-21.0 / 20)         # about -21 dBFS RMS
    loop *= target_rms / rms
    loop = np.tanh(loop * 1.1) / 1.1         # very soft safety limiter
    peak = np.max(np.abs(loop))
    if peak > 10 ** (-3.0 / 20):
        loop *= 10 ** (-3.0 / 20) / peak
    return loop


# ----------------------------------------------------------------- MIDI
def vlq(v):
    b = [v & 0x7F]
    v >>= 7
    while v:
        b.append((v & 0x7F) | 0x80)
        v >>= 7
    return bytes(reversed(b))


def write_midi(path):
    TPQ = 480
    tick = TPQ // 2                          # one eighth note
    prog = {'lead': (0, 80), 'counter': (1, 80), 'arp': (2, 80),
            'pad': (3, 89), 'bass': (4, 38)}   # synth lead / pad / synth bass
    chan_of = {'lead': 0, 'counter': 1, 'arp': 2, 'pad': 3, 'bass': 4,
               'kick': 9, 'rim': 9, 'hat': 9}
    tracks = []
    # conductor track
    us = int(60_000_000 / BPM)
    meta = (b'\x00\xff\x51\x03' + us.to_bytes(3, 'big') +
            b'\x00\xff\x58\x04\x04\x02\x18\x08' +
            b'\x00\xff\x59\x02\x01\x00' +
            b'\x00\xff\x03' + bytes([len('Pokequest Main Theme')]) + b'Pokequest Main Theme' +
            b'\x00\xff\x2f\x00')
    tracks.append(meta)
    groups = [['lead'], ['counter'], ['arp'], ['pad'], ['bass'], ['kick', 'rim', 'hat']]
    for g in groups:
        msgs = []
        ch0 = chan_of[g[0]]
        if g[0] in prog:
            msgs.append((0, 0, bytes([0xC0 | ch0, prog[g[0]][1]])))
        for ch, note, step, ln, vel in events:
            if ch not in g:
                continue
            c = chan_of[ch]
            on = step * tick
            off = (step + ln) * tick
            msgs.append((on, 1, bytes([0x90 | c, note, vel])))
            msgs.append((off, 0, bytes([0x80 | c, note, 0])))
        msgs.sort(key=lambda m: (m[0], m[1]))
        data = b''
        last = 0
        for t, _, m in msgs:
            data += vlq(t - last) + m
            last = t
        data += b'\x00\xff\x2f\x00'
        tracks.append(data)
    out = b'MThd' + (6).to_bytes(4, 'big') + (1).to_bytes(2, 'big') + \
          len(tracks).to_bytes(2, 'big') + TPQ.to_bytes(2, 'big')
    for t in tracks:
        out += b'MTrk' + len(t).to_bytes(4, 'big') + t
    open(path, 'wb').write(out)


if __name__ == '__main__':
    import sys
    outdir = sys.argv[1] if len(sys.argv) > 1 else '.'
    audio = render()
    pcm = (np.clip(audio, -1, 1) * 32767).round().astype(np.int16)
    wavfile.write(f'{outdir}/pokequest_main_theme.wav', SR, pcm)
    write_midi(f'{outdir}/pokequest_main_theme.mid')
    print('samples', len(pcm), 'seconds', len(pcm) / SR)
