import { expect, test, type Page } from "@playwright/test";

const ROUTES = ["/", "/movie/?id=1", "/how-it-works/", "/results/", "/about/"];
const SHOTS = "e2e/screenshots";

function trackErrors(page: Page): string[] {
  const errs: string[] = [];
  page.on("console", (m) => m.type() === "error" && errs.push(m.text()));
  page.on("pageerror", (e) => errs.push(e.message));
  return errs;
}

async function pickFive(page: Page) {
  await page.goto("/");
  const grid = page.getByRole("region", { name: "Start from a popular movie" });
  await expect(grid.getByRole("button", { name: /^Pick / }).first()).toBeAttached({ timeout: 30000 });
  for (let i = 0; i < 5; i++) {
    await grid.getByRole("button", { name: /^Pick / }).first().click({ force: true });
  }
}

test("every route loads without console errors", async ({ page }) => {
  const errs = trackErrors(page);
  for (const r of ROUTES) {
    await page.goto(r);
    await expect(page.locator("h1").first()).toBeVisible();
  }
  await page.waitForTimeout(500);
  expect(errs).toEqual([]);
});

test("five picks give twenty explained recommendations, and the slider changes the list", async ({ page }) => {
  const errs = trackErrors(page);
  await pickFive(page);
  const recs = page.getByRole("region", { name: "Your recommendations" });
  await expect(recs.locator("article")).toHaveCount(20, { timeout: 30000 });
  await expect(recs.getByText(/^Because you liked /).first()).toBeVisible();
  const before = await recs.locator("article h3").allInnerTexts();
  const thumb = page.getByRole("slider", { name: "Diversity" });
  await thumb.focus();
  for (let i = 0; i < 12; i++) await thumb.press("ArrowRight");
  await expect.poll(async () => (await recs.locator("article h3").allInnerTexts()).join("|"), { timeout: 15000 }).not.toBe(before.join("|"));
  expect(errs).toEqual([]);
});

test("picks persist across reloads and Start over clears them", async ({ page }) => {
  await pickFive(page);
  await page.reload();
  await expect(page.getByRole("group", { name: "Your picks" }).getByRole("button")).toHaveCount(5, { timeout: 15000 });
  await page.getByRole("button", { name: "Start over" }).click();
  await expect(page.getByText("No picks yet")).toBeVisible();
});

test("search palette opens with the keyboard and picks a movie", async ({ page }) => {
  await page.goto("/");
  await page.keyboard.press("Control+k");
  const box = page.getByPlaceholder("Type a title");
  await expect(box).toBeVisible();
  await box.fill("the");
  await page.getByRole("option").first().click();
  await expect(page.getByRole("group", { name: "Your picks" }).getByRole("button")).toHaveCount(1, { timeout: 10000 });
});

for (const [w, h, tag] of [[1440, 900, "desktop"], [390, 844, "mobile"]] as const) {
  for (const theme of ["dark", "light"] as const) {
    test(`screenshots ${tag} ${theme}`, async ({ page }) => {
      await page.setViewportSize({ width: w, height: h });
      await page.addInitScript((t) => localStorage.setItem("theme", t), theme);
      await pickFive(page);
      await expect(page.getByRole("region", { name: "Your recommendations" }).locator("article")).toHaveCount(20, { timeout: 30000 });
      await page.waitForTimeout(400);
      await page.screenshot({ path: `${SHOTS}/recommend-${tag}-${theme}.png`, fullPage: false });
      for (const [slug, path] of [["results", "/results/"], ["how", "/how-it-works/"], ["movie", "/movie/?id=1"]] as const) {
        await page.goto(path);
        await page.waitForTimeout(900);
        await page.screenshot({ path: `${SHOTS}/${slug}-${tag}-${theme}.png`, fullPage: false });
      }
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
      expect(overflow).toBe(false);
    });
  }
}
