// Screenshot the local evidence report. Requires Playwright and installed Chrome.
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const path = require('path');
const { pathToFileURL } = require('url');
(async () => {
  const root = path.resolve(process.argv[2] || 'results/step3');
  const browser = await chromium.launch({headless:true, executablePath:'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'});
  try {
    const page = await browser.newPage({viewport:{width:1240,height:1000}, deviceScaleFactor:1});
    await page.goto(pathToFileURL(path.join(root,'report.html')).href);
    await page.locator('#verification').screenshot({path:path.join(root,'verification.png')});
    await page.locator('#benchmarks').screenshot({path:path.join(root,'benchmarks.png')});
    console.log('Saved verification.png and benchmarks.png from the measured report.');
  } finally { await browser.close(); }
})();
