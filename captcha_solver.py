"""
Modernized reCAPTCHA Solver using Selenium, OpenCV, NumPy, Pillow, and Ultralytics YOLO.
Supports Python 3.9 - 3.14 with lazy model loading and in-memory image processing.
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image
import requests
from selenium.webdriver.common.by import By
from selenium.webdriver.remote.webdriver import WebDriver
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait
from ultralytics import YOLO

logger = logging.getLogger(__name__)



TARGET_MAP: dict[str, int | tuple[int, ...]] = {
    r"\b(bicycle|bike|cyclist)s?\b|xe\s*đạp": 1,
    r"\b(car|automobile|sedan)s?\b|ô\s*tô|xe\s*hơi|xe\s*con": 2,
    r"\b(motorcycle|motorbike|scooter)s?\b|xe\s*máy|xe\s*gắn\s*máy|mô\s*tô": 3,
    r"\b(bus|buses)\b|xe\s*buýt": 5,
    r"\b(truck)s?\b|xe\s*tải": 7,
    r"\b(boat|ship|vessel)s?\b|\b(?:thuyền|tàu\s*th(?:ủy|uỷ)|tàu\s*thuyền)\b": 8,
    r"\btraffic\s*lights?\b|đèn\s*giao\s*thông": 9,
    r"\b(fire\s*hydrant|hydrant)s?\b|trụ\s*cứu\s*(?:hỏa|hoả)|vòi\s*cứu\s*(?:hỏa|hoả)|trụ\s*nước\s*cứu\s*(?:hỏa|hoả)": 10,
}

_DEFAULT_MODEL: YOLO | None = None
_DEFAULT_MODEL_NAME = os.getenv("CAPTCHA_SOLVER_MODEL", "yolo11s.pt")
_MODEL_CACHE: dict[tuple[str, str | None], YOLO] = {}


def get_model(model_name: str | None = None, device: str | None = None) -> YOLO:
    """
    Lazily loads and caches the YOLO model to prevent slow module import times.
    """
    global _DEFAULT_MODEL
    name = model_name or _DEFAULT_MODEL_NAME
    cache_key = (name, device)
    if cache_key not in _MODEL_CACHE:
        logger.info("Loading YOLO model: %s", name)
        loaded = YOLO(name)
        if device:
            loaded.to(device)
        _MODEL_CACHE[cache_key] = loaded
    if model_name is None and device is None:
        _DEFAULT_MODEL = _MODEL_CACHE[cache_key]
    return _MODEL_CACHE[cache_key]


def __getattr__(name: str) -> Any:
    """
    PEP 562 lazy attribute access for backwards compatibility (e.g. captcha_solver.model).
    """
    if name == "model":
        return get_model()
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def parse_target_text(text: str) -> int:
    """
    Parses reCAPTCHA instruction text and maps it to the corresponding COCO class ID.
    Returns 1000 if not recognized.
    """
    clean_text = text.lower().strip()
    for pattern, class_id in TARGET_MAP.items():
        if re.search(pattern, clean_text):
            return class_id[0] if isinstance(class_id, tuple) else class_id
    return 1000


def go_to_recaptcha_iframe1(driver: WebDriver, timeout: float = 10.0) -> None:
    """Switches context to the initial reCAPTCHA checkbox iframe."""
    driver.switch_to.default_content()
    recaptcha_iframe1 = WebDriverWait(driver=driver, timeout=timeout).until(
        EC.presence_of_element_located(
            (By.XPATH, '//iframe[contains(@src, "anchor") or @title="reCAPTCHA"]')
        )
    )
    driver.switch_to.frame(recaptcha_iframe1)


def go_to_recaptcha_iframe2(driver: WebDriver, timeout: float = 10.0) -> None:
    """Switches context to the reCAPTCHA challenge modal iframe."""
    driver.switch_to.default_content()
    recaptcha_iframe2 = WebDriverWait(driver=driver, timeout=timeout).until(
        EC.presence_of_element_located(
            (By.XPATH, '//iframe[contains(@src, "bframe") or contains(@title, "challenge")]')
        )
    )
    driver.switch_to.frame(recaptcha_iframe2)


def get_target_num(driver: WebDriver, timeout: float = 10.0) -> int:
    """
    Extracts the target object keyword from the challenge title and returns its COCO class ID.
    """
    target_elem = WebDriverWait(driver, timeout).until(
        EC.presence_of_element_located((By.XPATH, '//div[@id="rc-imageselect"]//strong'))
    )
    return parse_target_text(target_elem.text)


def _to_numpy_image(image_input: str | np.ndarray | Image.Image | None) -> np.ndarray:
    """Converts a filepath, PIL Image, or ndarray into a standard RGB NumPy array."""
    if image_input is None:
        if os.path.exists("0.png"):
            image_input = "0.png"
        else:
            raise ValueError("No image provided and default '0.png' does not exist.")

    if isinstance(image_input, str):
        bgr = cv2.imread(image_input)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image from path: {image_input}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif isinstance(image_input, Image.Image):
        return np.asarray(image_input.convert("RGB"))
    elif isinstance(image_input, np.ndarray):
        return image_input
    else:
        raise TypeError(f"Unsupported image type: {type(image_input)}")


def calculate_grid_cell_3x3(xc: float, yc: float, img_w: float, img_h: float) -> int:
    """
    Maps (xc, yc) coordinates to 3x3 grid cell number (1 to 9).
    Row 0: 1, 2, 3
    Row 1: 4, 5, 6
    Row 2: 7, 8, 9
    """
    cell_w = img_w / 3.0
    cell_h = img_h / 3.0
    col = max(0, min(2, int(xc // cell_w)))
    row = max(0, min(2, int(yc // cell_h)))
    return row * 3 + col + 1


def calculate_grid_cells_4x4(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: float,
    img_h: float,
    min_overlap_ratio: float = 0.15,
) -> list[int]:
    """
    Calculates cells in a 4x4 grid (1 to 16) covered by a bounding box [x1, y1, x2, y2],
    filtering out minor border bleeds below min_overlap_ratio of a cell's area.
    """
    cell_w = img_w / 4.0
    cell_h = img_h / 4.0
    cell_area = cell_w * cell_h


    min_x = max(0.0, min(float(x1), float(x2)))
    max_x = min(float(img_w), max(float(x1), float(x2)))
    min_y = max(0.0, min(float(y1), float(y2)))
    max_y = min(float(img_h), max(float(y1), float(y2)))

    col_start = max(0, min(3, int(min_x // cell_w)))
    col_end = max(0, min(3, int((max_x - 1e-4) // cell_w)))
    row_start = max(0, min(3, int(min_y // cell_h)))
    row_end = max(0, min(3, int((max_y - 1e-4) // cell_h)))

    cells = []
    for r in range(row_start, row_end + 1):
        for c in range(col_start, col_end + 1):
            inter_w = max(0.0, min(max_x, (c + 1) * cell_w) - max(min_x, c * cell_w))
            inter_h = max(0.0, min(max_y, (r + 1) * cell_h) - max(min_y, r * cell_h))
            if cell_area > 0 and (inter_w * inter_h) / cell_area >= min_overlap_ratio:
                cells.append(r * 4 + c + 1)

    if not cells:
        xc = (min_x + max_x) / 2.0
        yc = (min_y + max_y) / 2.0
        col = max(0, min(3, int(xc // cell_w)))
        row = max(0, min(3, int(yc // cell_h)))
        cells.append(row * 4 + col + 1)

    return cells


def get_answers(
    target_num: int | Sequence[int],
    image: str | np.ndarray | Image.Image | None = None,
    yolo_model: YOLO | None = None,
    conf_threshold: float = 0.30,
) -> list[int]:
    """
    Performs object detection on a 3x3 reCAPTCHA image and returns the matching cell indices (1-9).
    """
    img_rgb = _to_numpy_image(image)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    model_instance = yolo_model or get_model()
    results = model_instance.predict(img_bgr, conf=conf_threshold, verbose=False)

    target_set = {target_num} if isinstance(target_num, (int, float)) else set(target_num)
    img_h, img_w = img_rgb.shape[:2]
    answers: set[int] = set()

    boxes = results[0].boxes
    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            cls_id = int(box.cls[0].item())
            if cls_id in target_set:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                xc = (x1 + x2) / 2.0
                yc = (y1 + y2) / 2.0
                cell = calculate_grid_cell_3x3(xc, yc, img_w, img_h)
                answers.add(cell)

    return sorted(list(answers))


def get_occupied_cells(vertices: Sequence[int]) -> list[int]:
    """
    Preserved helper for backwards compatibility.
    Calculates cell span given a set of cell indices in a 4x4 grid.
    """
    if not vertices:
        return []
    occupied_cells = set()
    rows, cols = zip(*[((v - 1) // 4, (v - 1) % 4) for v in vertices])
    for i in range(min(rows), max(rows) + 1):
        for j in range(min(cols), max(cols) + 1):
            occupied_cells.add(4 * i + j + 1)
    return sorted(list(occupied_cells))


def get_answers_4(
    target_num: int | Sequence[int],
    image: str | np.ndarray | Image.Image | None = None,
    yolo_model: YOLO | None = None,
    conf_threshold: float = 0.30,
    min_overlap_ratio: float = 0.15,
) -> list[int]:
    """
    Performs object detection on a 4x4 reCAPTCHA image and returns all matching cell indices (1-16).
    """
    img_rgb = _to_numpy_image(image)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    model_instance = yolo_model or get_model()
    results = model_instance.predict(img_bgr, conf=conf_threshold, verbose=False)

    target_set = {target_num} if isinstance(target_num, (int, float)) else set(target_num)
    img_h, img_w = img_rgb.shape[:2]
    answers: set[int] = set()

    boxes = results[0].boxes
    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            cls_id = int(box.cls[0].item())
            if cls_id in target_set:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cells = calculate_grid_cells_4x4(
                    x1, y1, x2, y2, img_w, img_h, min_overlap_ratio=min_overlap_ratio
                )
                answers.update(cells)

    return sorted(list(answers))


def get_all_captcha_img_urls(driver: WebDriver, timeout: float = 10.0) -> list[str]:
    """Retrieves image URLs from the current reCAPTCHA challenge modal."""
    images = WebDriverWait(driver, timeout).until(
        EC.presence_of_all_elements_located((By.XPATH, '//div[@id="rc-imageselect-target"]//img'))
    )
    urls = []
    for img in images:
        src = img.get_attribute("src")
        if src:
            urls.append(src)
    return urls


def download_img(
    name: str | int,
    url: str | None = None,
    session: requests.Session | None = None,
    save_to_disk: bool = True,
    timeout: float = 15.0,
) -> np.ndarray:
    """
    Downloads image from URL with in-memory decoding and optional disk caching.
    Supports both download_img(name, url) and download_img(url).
    """
    if url is None:
        target_url = str(name)
        file_name = "0"
    else:
        target_url = url
        file_name = str(name)

    client = session or requests
    response = client.get(target_url, timeout=timeout)
    response.raise_for_status()


    arr = np.frombuffer(response.content, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to decode image from URL: {target_url}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if save_to_disk:
        out_path = f"{file_name}.png" if not file_name.endswith(".png") else file_name
        cv2.imwrite(out_path, bgr)

    return rgb


def get_all_new_dynamic_captcha_img_urls(
    answers: Sequence[int],
    before_img_urls: Sequence[str],
    driver: WebDriver,
    timeout: float = 10.0,
) -> tuple[bool, list[str]]:
    """
    Verifies if dynamic captcha replacement tiles have finished loading new images.
    """
    try:
        images = WebDriverWait(driver, timeout).until(
            EC.presence_of_all_elements_located((By.XPATH, '//div[@id="rc-imageselect-target"]//img'))
        )
        img_urls = [img.get_attribute("src") or "" for img in images]
    except Exception:
        return False, []

    if len(img_urls) < max(answers, default=0):
        return False, img_urls

    for answer in answers:
        idx = answer - 1
        if idx < len(img_urls) and idx < len(before_img_urls):
            if not img_urls[idx] or img_urls[idx] == before_img_urls[idx]:
                return False, img_urls

    return True, img_urls


def paste_new_img_on_main_img(
    main: str | np.ndarray | Image.Image,
    new: str | np.ndarray | Image.Image,
    loc: int,
    save_to_disk: bool = True,
    output_path: str = "0.png",
) -> np.ndarray:
    """
    Dynamically pastes a replacement tile image at grid location loc (1-9) on the main 3x3 image.
    Works for any image resolution and avoids hardcoded slice boundaries.
    """
    main_rgb = _to_numpy_image(main).copy()
    new_rgb = _to_numpy_image(new)

    h, w = main_rgb.shape[:2]
    cell_h = h // 3
    cell_w = w // 3

    row = (loc - 1) // 3
    col = (loc - 1) % 3

    y_start = row * cell_h
    y_end = (row + 1) * cell_h if row < 2 else h
    x_start = col * cell_w
    x_end = (col + 1) * cell_w if col < 2 else w

    target_h = y_end - y_start
    target_w = x_end - x_start


    if new_rgb.shape[0] != target_h or new_rgb.shape[1] != target_w:
        new_rgb = cv2.resize(new_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)

    main_rgb[y_start:y_end, x_start:x_end] = new_rgb

    if save_to_disk:
        bgr = cv2.cvtColor(main_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, bgr)

    return main_rgb


class CaptchaSolver:
    """
    Object-oriented reCAPTCHA solver providing session management and configurable parameters.
    """

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        conf_threshold: float = 0.30,
        timeout: float = 10.0,
        max_attempts: int = 15,
    ) -> None:
        self.model_name = model_name or _DEFAULT_MODEL_NAME
        self.device = device
        self.conf_threshold = conf_threshold
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.model = get_model(model_name, device)
        self.session = requests.Session()

    def solve(self, driver: WebDriver) -> bool:
        """Solves reCAPTCHA v2 using the configured solver instance."""
        return solve_recaptcha(
            driver=driver,
            model=self.model,
            timeout=self.timeout,
            max_attempts=self.max_attempts,
            conf_threshold=self.conf_threshold,
            session=self.session,
        )


def solve_recaptcha(
    driver: WebDriver,
    model: YOLO | None = None,
    timeout: float = 10.0,
    max_attempts: int = 15,
    conf_threshold: float = 0.30,
    session: requests.Session | None = None,
) -> bool:
    """
    Main function to solve reCAPTCHA challenges via Selenium WebDriver.
    Handles static 3x3, dynamic 3x3 replacement, and 4x4 squares challenges.
    """
    yolo_model = model or get_model()
    http_session = session or requests.Session()

    try:
        go_to_recaptcha_iframe1(driver, timeout=timeout)
        checkbox = WebDriverWait(driver, timeout).until(
            EC.element_to_be_clickable((By.XPATH, '//div[@class="recaptcha-checkbox-border"]'))
        )
        checkbox.click()


        time.sleep(1.0)
        if len(driver.find_elements(By.XPATH, '//span[contains(@class, "recaptcha-checkbox-checked")]')) > 0:
            logger.info("reCAPTCHA solved directly by checkbox.")
            driver.switch_to.default_content()
            return True

        go_to_recaptcha_iframe2(driver, timeout=timeout)
    except Exception as exc:
        logger.warning("Error initiating reCAPTCHA: %s", exc)
        return False

    attempt = 0
    while attempt < max_attempts:
        attempt += 1
        logger.info("Solve attempt %d / %d", attempt, max_attempts)
        try:
            reload_btn = WebDriverWait(driver, timeout).until(
                EC.element_to_be_clickable((By.ID, "recaptcha-reload-button"))
            )
            title_wrapper = WebDriverWait(driver, timeout).until(
                EC.presence_of_element_located((By.ID, "rc-imageselect"))
            )
            target_num = get_target_num(driver, timeout=timeout)

            if target_num == 1000:
                logger.info("Target class unknown or unsupported; reloading challenge.")
                reload_btn.click()
                time.sleep(1.5)
                continue

            title_text = title_wrapper.text.lower()
            if "squares" in title_text or "tất cả các hình vuông" in title_text or "tất cả hình vuông" in title_text:
                captcha_type = "squares"
                logger.info("Detected 4x4 squares challenge.")
                img_urls = get_all_captcha_img_urls(driver, timeout=timeout)
                if not img_urls:
                    reload_btn.click()
                    continue
                main_img = download_img("0", img_urls[0], session=http_session, save_to_disk=False, timeout=timeout)
                answers = get_answers_4(target_num, main_img, yolo_model=yolo_model, conf_threshold=conf_threshold)
                if not answers or len(answers) >= 16:
                    reload_btn.click()
                    time.sleep(1.5)
                    continue

            elif "none" in title_text or "không có" in title_text or "không còn" in title_text or "mới" in title_text:
                captcha_type = "dynamic"
                logger.info("Detected 3x3 dynamic replacement challenge.")
                img_urls = get_all_captcha_img_urls(driver, timeout=timeout)
                if not img_urls:
                    reload_btn.click()
                    continue
                main_img = download_img("0", img_urls[0], session=http_session, save_to_disk=False, timeout=timeout)
                answers = get_answers(target_num, main_img, yolo_model=yolo_model, conf_threshold=conf_threshold)
                if len(answers) < 1:
                    reload_btn.click()
                    time.sleep(1.5)
                    continue

            else:
                captcha_type = "selection"
                logger.info("Detected 3x3 standard selection challenge.")
                img_urls = get_all_captcha_img_urls(driver, timeout=timeout)
                if not img_urls:
                    reload_btn.click()
                    continue
                main_img = download_img("0", img_urls[0], session=http_session, save_to_disk=False, timeout=timeout)
                answers = get_answers(target_num, main_img, yolo_model=yolo_model, conf_threshold=conf_threshold)
                if len(answers) < 1:
                    reload_btn.click()
                    time.sleep(1.5)
                    continue


            for answer in answers:
                cell_elem = WebDriverWait(driver, timeout).until(
                    EC.element_to_be_clickable((By.XPATH, f'(//div[@id="rc-imageselect-target"]//td)[{answer}]'))
                )
                cell_elem.click()
                time.sleep(0.3)


            if captcha_type == "dynamic":
                dynamic_loops = 0
                while answers and dynamic_loops < 5:
                    dynamic_loops += 1
                    before_img_urls = img_urls
                    is_new = False
                    for _ in range(15):
                        is_new, img_urls = get_all_new_dynamic_captcha_img_urls(
                            answers, before_img_urls, driver, timeout=timeout
                        )
                        if is_new:
                            break
                        time.sleep(0.8)

                    if not is_new or len(img_urls) < max(answers, default=0):
                        break

                    for answer in answers:
                        tile_idx = answer - 1
                        new_tile = download_img(
                            f"{answer}", img_urls[tile_idx], session=http_session, save_to_disk=False, timeout=timeout
                        )
                        main_img = paste_new_img_on_main_img(main_img, new_tile, answer, save_to_disk=False)

                    answers = get_answers(
                        target_num, main_img, yolo_model=yolo_model, conf_threshold=conf_threshold
                    )
                    for answer in answers:
                        cell_elem = WebDriverWait(driver, timeout).until(
                            EC.element_to_be_clickable(
                                (By.XPATH, f'(//div[@id="rc-imageselect-target"]//td)[{answer}]')
                            )
                        )
                        cell_elem.click()
                        time.sleep(0.3)


            verify_btn = WebDriverWait(driver, timeout).until(
                EC.element_to_be_clickable((By.ID, "recaptcha-verify-button"))
            )
            verify_btn.click()
            time.sleep(1.5)


            try:
                go_to_recaptcha_iframe1(driver, timeout=2.0)
                WebDriverWait(driver, 3.0).until(
                    EC.presence_of_element_located((By.XPATH, '//span[contains(@class, "recaptcha-checkbox-checked")]'))
                )
                logger.info("reCAPTCHA successfully solved!")
                driver.switch_to.default_content()
                return True
            except Exception:

                go_to_recaptcha_iframe2(driver, timeout=timeout)

        except Exception as exc:
            logger.warning("Attempt error: %s", exc)
            time.sleep(1.0)

    driver.switch_to.default_content()
    return False
