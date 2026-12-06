"""Exercise the local Web UI using Microsoft Edge and actual downloads."""

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from shared.metrics import evaluate
from tools.smoke_medsam import dev_image


def png(pixels):
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return dict(name="sample.png", mimeType="image/png", buffer=buffer.getvalue())


def download(page, element):
    with page.expect_download() as event:
        page.locator(element).click()
    return Path(event.value.path()).read_bytes()


def check(page, url, real):
    page.goto(url)
    page.locator("#task").select_option("chase_db1")
    expect(page.locator('#model option[value="unet"]')).to_have_js_property("disabled", True)
    model = "medsam" if real else "mock"
    if real:
        assert page.locator('#model option[value="mock"]').count() == 0
    page.locator("#model").select_option(model)
    if real:
        image, _ = dev_image("chase_db1")
    else:
        image = np.full((64, 96, 3), 123, dtype=np.uint8)
        image[18:41, 25:68, 1] = 220
        page.locator("#image-file").set_input_files(
            dict(name="invalid.png", mimeType="image/png", buffer=b"not a PNG"))
        expect(page.locator("#status")).to_contain_text("无法读取")
    page.locator("#image-file").set_input_files(png(image))
    expect(page.locator("#source")).to_be_visible()
    if real:
        expect(page.locator("#run")).to_be_disabled()
        rect = page.locator("#source").bounding_box()
        start = (rect["x"] + rect["width"] * .25, rect["y"] + rect["height"] * .25)
        end = (rect["x"] + rect["width"] * .75, rect["y"] + rect["height"] * .75)
        page.mouse.move(*start)
        page.mouse.down()
        page.mouse.move(*end)
        page.mouse.up()
        expect(page.locator("#box-count")).to_have_text("1 个框")
    page.locator("#run").click()
    expect(page.locator("#overlay")).to_be_visible(timeout=90_000)
    expect(page.locator("#metrics-empty")).to_have_text("未提供真实标注。")
    saved = json.loads(download(page, "#download-json"))
    assert saved["metrics"] is None and saved["model_id"] == model and saved["mock"] is not real
    if real:
        assert saved["device"] == "cuda:0" and saved["prompt_source"] == "manual"
        assert saved["checkpoint_sha256"] and saved["config_sha256"]
        actual = saved["boxes"][0]
        target = [image.shape[1] * .25, image.shape[0] * .25, image.shape[1] * .75, image.shape[0] * .75]
        assert max(abs(a - b) for a, b in zip(actual, target)) <= 4, (actual, target)
        mask = np.asarray(Image.open(io.BytesIO(download(page, "#download-mask"))))
        assert mask.shape == image.shape[:2] and np.isin(mask, (0, 255)).all()
        print(f"PASS real CUDA Web inference, box mapping {actual}, original-size PNG and no-GT export", flush=True)
        return

    expect(page.locator("#mock")).to_be_visible()
    page.locator("#gt-file").set_input_files(png(np.zeros((17, 17), np.uint8)))
    page.locator("#run").click()
    expect(page.locator("#status")).to_contain_text("尺寸与原图不一致")
    gt = np.zeros(image.shape[:2], np.uint8)
    gt[18:41, 25:68] = 1
    page.locator("#gt-file").set_input_files(png(gt * 255))
    page.locator("#run").click()
    expect(page.locator("#metrics")).to_be_visible()
    mask = np.asarray(Image.open(io.BytesIO(download(page, "#download-mask"))))
    saved = json.loads(download(page, "#download-json"))
    assert saved["metrics"] == evaluate((mask != 0).astype(np.uint8), gt)
    assert b'"dice"' in download(page, "#download-csv")
    page.locator("#opacity").fill("0")
    assert page.locator("#overlay").evaluate("canvas => canvas.getContext('2d').getImageData(30, 30, 1, 1).data[1]") == 220
    print("PASS mock labeling, unavailable models, invalid image, no GT, incorrect GT size, opacity, PNG/JSON/CSV and shared metrics", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--browser-channel", default="msedge" if sys.platform == "win32" else None)
    args = parser.parse_args()
    command = [sys.executable, "-u", "-m", "web.app", "--port", "0", "--device", "cuda:0"]
    if not args.real:
        command.append("--allow-mock")
    server = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    try:
        ready = server.stdout.readline().strip()
        if not ready:
            raise RuntimeError("Local Web server did not start")
        print(ready, flush=True)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=args.browser_channel, headless=True)
            page = browser.new_page(viewport={"width": 1220, "height": 880}, accept_downloads=True)
            check(page, ready.split()[0], args.real)
            if args.screenshot:
                with args.screenshot.open("xb") as stream:
                    stream.write(page.screenshot(full_page=True))
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=10)
