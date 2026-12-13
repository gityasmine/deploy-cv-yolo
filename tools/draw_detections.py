"""Dessine les détections de v1 et v2 côte à côte : la version par défaut via la gateway,
l'autre via TorchServe (/predictions/yolo/<version>, les deux versions étant chargées).

    python tools/draw_detections.py samples/street.jpg docs/captures/detections_v1_v2.png
"""
import json
import sys
import urllib.request

from PIL import Image, ImageDraw, ImageFont

GATEWAY = "http://localhost:8000/predict"
TS = "http://localhost:8085/predictions/yolo/{}"


def gateway_predict(path):
    boundary = "----tp7"
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"img.jpg\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode() + open(path, "rb").read() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(GATEWAY, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    return json.load(urllib.request.urlopen(req))


def ts_predict(path, version):
    req = urllib.request.Request(TS.format(version), data=open(path, "rb").read(),
                                 headers={"Content-Type": "application/octet-stream"})
    d = json.load(urllib.request.urlopen(req))
    return {"model_version": d["model_version"],
            "detections": [{"confidence": b["conf"], "box": dict(zip(("x1", "y1", "x2", "y2"), b["xyxy"]))} for b in d["boxes"]]}


def draw(path, result, scale=2):
    img = Image.open(path).convert("RGB")
    img = img.resize((img.width * scale, img.height * scale))
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=13)
    for det in result["detections"]:
        b = det["box"]; c = det["confidence"]
        color = (0, 200, 80) if c >= 0.5 else (255, 170, 0)
        d.rectangle([b["x1"] * scale, b["y1"] * scale, b["x2"] * scale, b["y2"] * scale], outline=color, width=2)
        d.text((b["x1"] * scale, b["y1"] * scale - 14), f"{c:.2f}", fill=color, font=font)
    n = len(result["detections"]); n5 = sum(x["confidence"] >= 0.5 for x in result["detections"])
    banner = Image.new("RGB", (img.width, 30), (30, 30, 30))
    ImageDraw.Draw(banner).text((8, 7), f"{result['model_version']} : {n} personnes (vert : conf >= 0.5, {n5})",
                                fill=(255, 255, 255), font=ImageFont.load_default(size=15))
    out = Image.new("RGB", (img.width, img.height + 30)); out.paste(banner, (0, 0)); out.paste(img, (0, 30))
    return out


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    served = gateway_predict(src)  # version par défaut, via la gateway
    other = "v2" if served["model_version"] == "v1" else "v1"
    results = {served["model_version"]: draw(src, served), other: draw(src, ts_predict(src, other))}
    left, right = results["v1"], results["v2"]
    out = Image.new("RGB", (left.width + right.width + 10, left.height), (255, 255, 255))
    out.paste(left, (0, 0)); out.paste(right, (left.width + 10, 0)); out.save(dst)
    print("écrit", dst)
