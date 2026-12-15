import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  timeout: 60000,
  use: { baseURL: "http://localhost:3100", channel: undefined },
  webServer: { command: "npx serve out -l 3100 --no-clipboard", url: "http://localhost:3100", reuseExistingServer: false, timeout: 60000 },
});
