const {test} = require("@playwright/test");

test("probe page errors", async ({page}) => {
  const errors = [];
  page.on("pageerror", e => errors.push(e.stack || e.message));
  await page.goto("/");
  await page.waitForTimeout(3000);
  console.log("PAGE ERRORS:\n" + errors.join("\n\n"));
  if (errors.length) {
    throw new Error("page errors present");
  }
});