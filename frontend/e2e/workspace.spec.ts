import { expect, test } from "@playwright/test";
import path from "node:path";

test("runs a real prediction and reopens its saved explanation", async ({ page, request }) => {
  const ready = await request.get("/api/v1/ready");
  expect(ready.ok()).toBeTruthy();
  await page.goto("/");
  await expect(page.getByText("Model ready")).toBeVisible();
  await page.getByRole("button", { name: "Run prediction" }).click();
  await expect(page.getByText("Choose a machine.")).toBeVisible();

  await page.getByRole("button", { name: "Use sample" }).click();
  const submitted = page.waitForResponse((response) => response.url().endsWith("/api/v1/predictions") && response.request().method() === "POST");
  await page.getByRole("button", { name: "Run prediction" }).click();
  const response = await submitted;
  expect(response.status()).toBe(201);
  const prediction = await response.json();
  const result = page.getByRole("region", { name: "Prediction result" });
  await expect(result.getByText("Estimated failure probability")).toBeVisible();
  await result.getByRole("button", { name: "Show SHAP explanation" }).click();
  await expect(result.getByText(/Starting probability/)).toBeVisible();
  if (process.env.MAINTAI_SCREENSHOT_DIR) {
    await page.screenshot({ path: path.join(process.env.MAINTAI_SCREENSHOT_DIR, "prediction-workspace.png"), fullPage: true });
  }

  await page.getByRole("button", { name: "Prediction history" }).click();
  await expect(page.getByRole("table")).toBeVisible();
  await page.getByRole("table").locator("tbody tr").first().getByRole("button").click();
  await expect(page.getByRole("region", { name: "Prediction result" })).toBeVisible();
  const saved = await request.get(`/api/v1/predictions/${prediction.id}`);
  expect((await saved.json()).probability).toBe(prediction.probability);

  await page.getByRole("button", { name: "Model performance" }).click();
  await expect(page.getByRole("heading", { name: "F2 score" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Inspection burden" })).toBeVisible();
  if (process.env.MAINTAI_SCREENSHOT_DIR) {
    await page.setViewportSize({ width: 1280, height: 950 });
    await page.screenshot({ path: path.join(process.env.MAINTAI_SCREENSHOT_DIR, "model-performance.png"), fullPage: false });
  }
});

test("handles unavailable machines and preserves the mobile layout", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.route("**/api/v1/machines", (route) => route.fulfill({
    status: 503, json: { detail: "The machine list is temporarily unavailable." },
  }));
  await page.goto("/");
  await expect(page.getByRole("alert").filter({ hasText: "The machine list is temporarily unavailable." })).toBeVisible();
  await expect(page.getByRole("button", { name: "Run prediction" })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Model performance" })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});
