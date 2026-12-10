# reCAPTCHA Solver

Automated reCAPTCHA v2 solver powered by Ultralytics YOLO, Selenium 4, and OpenCV.

> [!WARNING]
> **Legal & Terms of Service Disclaimer**
>
> This project is provided for **educational and research purposes only**.
> Using automated tools to interact with or solve Google reCAPTCHA challenges may violate **Google's Terms of Service (ToS)** and the terms of the websites you interact with.
> The author(s) and contributors are not responsible for any misuse, account bans, IP blocks, or legal consequences resulting from the use of this software. Use at your own risk.

## Requirements

- Python >= 3.9
- Google Chrome (Selenium 4 automatically manages `chromedriver` via Selenium Manager)

## Installation

```bash
pip install -r requirements.txt
```

Or install as a package:

```bash
pip install -e .
```

## Usage

### Function-based

```python
from selenium import webdriver
from captcha_solver import solve_recaptcha

driver = webdriver.Chrome()
try:
    driver.get("https://google.com/recaptcha/api2/demo")
    success = solve_recaptcha(driver)
    print(f"Solved: {success}")
finally:
    driver.quit()
```

### Class-based

```python
from selenium import webdriver
from captcha_solver import CaptchaSolver

solver = CaptchaSolver(
    model_name="yolov8n.pt",
    conf_threshold=0.25,
    max_attempts=10,
)

driver = webdriver.Chrome()
try:
    driver.get("https://google.com/recaptcha/api2/demo")
    success = solver.solve(driver)
    print(f"Solved: {success}")
finally:
    driver.quit()
```

## License

This project is licensed under the [MIT License](LICENSE).
