"""Exercise the ACE Music endpoints of a running local KoboldCpp server."""
import argparse
import array
import io
import json
import urllib.request
import wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5001)
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}/api/extra/"

    def request(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as response:
            return response.read()

    assert json.loads(request("version"))["musicfamily"] == "ace_music"
    song = dict(caption="Soft acoustic pop with clear lead vocals", lyrics="We follow the river home",
                duration=4, seed=42, vocal_language="en", inference_steps=3, stereo=True)
    plan = json.loads(request("music/prepare", song))
    codes = plan["ace_music_plan"]["codes"]
    assert 2 <= len(codes) <= 100 and all(isinstance(c, int) and 0 <= c < 32768 for c in codes)
    print(f"Prepared {len(codes)} frames")
    abc = "X:1\nM:3/4\nL:1/4\nQ:1/4=90\nK:Am\nA B c | e d A |\n"
    scored = json.loads(request("music/prepare", dict(song, abc=abc, generate_score=True)))
    assert scored["abc"] == abc
    prompt = scored["ace_music_plan"]["prompt"]
    assert all(field in prompt for field in ("bpm: 90", "timesignature: 3", "keyscale: A minor"))
    composed = json.loads(request("music/prepare", dict(song, generate_score=True)))
    assert composed["abc"].strip() and composed["ace_music_plan"]["codes"]
    with wave.open(io.BytesIO(request("music/generate", plan))) as wav:
        assert wav.getframerate() == 48000 and wav.getnchannels() == 2 and wav.getsampwidth() == 2
        assert wav.getnframes() == len(codes) * 1920
        pcm = array.array("h", wav.readframes(wav.getnframes()))
        assert max(pcm) > 0 and min(pcm) < 0
    mp3 = request("music/generate", dict(plan, stereo=False, use_mp3=True))
    assert mp3.startswith(b"ID3") or mp3[:1] == b"\xff"
    print("Stereo WAV and mono MP3 passed")


if __name__ == "__main__":
    main()
