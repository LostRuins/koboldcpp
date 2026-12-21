"""Exercise the Audio.cpp ACE-Step endpoints of a running local KoboldCpp server."""
import argparse
import array
import base64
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

    assert json.loads(request("version"))["musicfamily"] == "ace_step"
    song = dict(caption="Mellow acoustic piano and brushed drums", lyrics="[Instrumental]",
                duration=5, seed=42, vocal_language="en", inference_steps=2, stereo=True,
                rewrite_caption=False)

    def render(params):
        data = request("music/generate", params)
        with wave.open(io.BytesIO(data)) as wav:
            assert wav.getframerate() == 48000 and wav.getnchannels() == 2 and wav.getsampwidth() == 2
            pcm = array.array("h", wav.readframes(wav.getnframes()))
            assert max(pcm) > 0 and min(pcm) < 0
            print(f"Rendered {wav.getnframes()} stereo frames", flush=True)
        return data

    direct = render(song)
    meta = json.loads(request("music/prepare", dict(song, gen_codes=False)))
    assert not meta.get("audio_codes") and meta["caption"] == song["caption"]
    assert meta["duration"] == song["duration"] and meta["seed"] == song["seed"]
    assert meta["musicfamily"] == "ace_step" and meta.get("bpm"), meta
    print("Metadata planning passed", flush=True)
    plan = json.loads(request("music/prepare", dict(meta, gen_codes=True)))
    codes = [int(code) for code in plan["audio_codes"].split(",")]
    assert codes and all(0 <= code < 64000 for code in codes)
    print(f"Prepared {len(codes)} audio codes", flush=True)
    render(plan)
    mp3 = request("music/generate", dict(song, music_reference_audio_data=base64.b64encode(direct).decode(),
                                         stereo=False, use_mp3=True))
    assert mp3.startswith(b"ID3") or mp3[:1] == b"\xff"
    print("Cover and mono MP3 passed")


if __name__ == "__main__":
    main()
