import { defineConfig, devices } from "@playwright/test";

const address = "http://127.0.0.1:13000";

export default defineConfig({
  testDir: "./e2e",
  workers: 1,
  use: {
    ...devices["Desktop Chrome"],
    channel: process.env.MAINTAI_BROWSER_CHANNEL || undefined,
    baseURL: address,
    trace: "retain-on-failure",
  },
  webServer: {
    command: "npm run dev -- --port 13000",
    url: address,
    timeout: 60_000,
    reuseExistingServer: !process.env.CI,
  },
});
