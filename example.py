"""
Example usage of modernized reCAPTCHA Solver with modern Selenium 4.
Selenium 4 automatically manages drivers via built-in Selenium Manager.
"""

import sys

sys.dont_write_bytecode = True

from selenium import webdriver
from captcha_solver import solve_recaptcha, CaptchaSolver

def run_functional_example():
    driver = webdriver.Chrome()
    try:
        driver.get("https://google.com/recaptcha/api2/demo")
        success = solve_recaptcha(driver)
        print(f"Solved: {success}")
        input("Press Enter to close browser...")
    finally:
        driver.quit()

def run_oop_example():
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
        input("Press Enter to close browser...")
    finally:
        driver.quit()

if __name__ == "__main__":
    run_functional_example()
